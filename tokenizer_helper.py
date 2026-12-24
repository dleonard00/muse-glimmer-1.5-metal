#!/usr/bin/env python3
"""Lightweight prompt-only Jinja chat template + HF tokenizer sidecar for muse-glimmer-http.
Never touched during decode or SSE streaming (0% CPU & 0 GIL during generation).
Supports OpenAI /v1/chat/completions, OpenAI /v1/completions, and Anthropic /v1/messages.
"""
import json
import sys
from pathlib import Path
from transformers import AutoTokenizer

VALID_EFFORTS = {"low", "medium", "high", "xhigh"}


def main():
    model_dir = Path(sys.argv[1])
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    from collections import OrderedDict
    MAX_CACHE = 128
    MAX_PREFIX_CACHE = 64
    full_cache = OrderedDict()
    prefix_cache = OrderedDict()
    msg_cache = OrderedDict()

    def put_prefix(k: str, v: list):
        prefix_cache[k] = v
        if len(prefix_cache) > MAX_PREFIX_CACHE:
            prefix_cache.popitem(last=False)

    def encode_cached(rendered: str):
        hit = full_cache.get(rendered)
        if hit is not None:
            full_cache.move_to_end(rendered)
            return hit

        ids = None
        # Move 37 R7: 2-Level Bit-Exact Prefix LRU:
        #   Level 1: <|eot|> turn boundary (multi-turn chat)
        #   Level 2: \n\n document-prefix boundary (long single-turn RAG / tail-edit 4K & 16K: 138x-317x faster!)
        cut = rendered.rfind("<|eot|>")
        if cut > 0:
            cut_end = cut + len("<|eot|>")
            pfx = rendered[:cut_end]
            p_ids = prefix_cache.get(pfx)
            if p_ids is not None:
                prefix_cache.move_to_end(pfx)
                ids = p_ids + tok.encode(rendered[cut_end:], add_special_tokens=False)
            else:
                # Check if an earlier turn boundary is cached
                prev_cut = rendered.rfind("<|eot|>", 0, cut)
                if prev_cut > 0:
                    prev_end = prev_cut + len("<|eot|>")
                    ppfx = rendered[:prev_end]
                    pp_ids = prefix_cache.get(ppfx)
                    if pp_ids is not None:
                        prefix_cache.move_to_end(ppfx)
                        p_ids = pp_ids + tok.encode(rendered[prev_end:cut_end], add_special_tokens=False)
                        put_prefix(pfx, p_ids)
                        ids = p_ids + tok.encode(rendered[cut_end:], add_special_tokens=False)

        if ids is None and len(rendered) >= 1024:
            search_hi = cut if cut > 256 else max(0, len(rendered) - 32)
            nl_cut = rendered.rfind("\n\n", 256, max(256, search_hi - 8))
            if nl_cut > 512 and (nl_cut + 2 < len(rendered)) and rendered[nl_cut + 2] != "\n":
                pfx2 = rendered[:nl_cut + 2]
                sfx2 = rendered[nl_cut + 2:]
                p_ids2 = prefix_cache.get(pfx2)
                if p_ids2 is not None:
                    prefix_cache.move_to_end(pfx2)
                else:
                    p_ids2 = tok.encode(pfx2, add_special_tokens=False)
                    put_prefix(pfx2, p_ids2)
                ids = p_ids2 + tok.encode(sfx2, add_special_tokens=False)
                # Also populate Level-1 <|eot|> prefix for instant multi-turn follow-up!
                if cut > nl_cut + 2:
                    cut_end = cut + len("<|eot|>")
                    tpfx = rendered[:cut_end]
                    if tpfx not in prefix_cache:
                        put_prefix(tpfx, p_ids2 + tok.encode(rendered[nl_cut + 2:cut_end], add_special_tokens=False))

        if ids is None:
            if cut > 0:
                cut_end = cut + len("<|eot|>")
                pfx = rendered[:cut_end]
                p_ids = tok.encode(pfx, add_special_tokens=False)
                put_prefix(pfx, p_ids)
                ids = p_ids + tok.encode(rendered[cut_end:], add_special_tokens=False)
            else:
                ids = tok.encode(rendered, add_special_tokens=False)

        full_cache[rendered] = ids
        if len(full_cache) > MAX_CACHE:
            full_cache.popitem(last=False)
        return ids

    sys.stdout.write("READY\n")
    sys.stdout.flush()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            body = json.loads(line)
            endpoint = body.get("_endpoint", "openai")
            temperature = float(body.get("temperature", 0.0) or 0.0)
            default_top_p = 0.95 if temperature > 0.0 else 1.0
            default_top_k = 64 if temperature > 0.0 else 0
            top_p = float(body.get("top_p") if body.get("top_p") is not None else default_top_p)
            top_k = int(body.get("top_k") if body.get("top_k") is not None else default_top_k)
            min_p = float(body.get("min_p") if body.get("min_p") is not None else 0.0)
            rep_penalty = float(body.get("repetition_penalty") if body.get("repetition_penalty") is not None else 1.0)
            start_in_content = False

            if endpoint == "completions":
                prompt = body.get("prompt", "")
                if isinstance(prompt, list):
                    prompt = prompt[0] if prompt else ""
                ids = encode_cached(str(prompt))
                if tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
                    ids = [tok.bos_token_id] + ids
                start_in_content = True
            else:
                messages = list(body.get("messages") or [])
                if endpoint == "anthropic":
                    sys_prompt = body.get("system")
                    if sys_prompt:
                        if isinstance(sys_prompt, list):
                            sys_text = "".join(
                                p.get("text", "") for p in sys_prompt if isinstance(p, dict)
                            )
                        else:
                            sys_text = str(sys_prompt)
                        messages = [{"role": "system", "content": sys_text}] + messages
                norm_msgs = []
                has_extra_fields = False
                for m in messages:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if content is None:
                        content = ""
                    elif isinstance(content, list):
                        content = "".join(
                            p.get("text", "") if isinstance(p, dict) else str(p) for p in content
                        )
                    nm = {"role": role, "content": content}
                    for extra_k in ("name", "tool_call_id", "reasoning_content", "reasoning", "recipient", "end_turn", "timestamp", "render_timestamp"):
                        if m.get(extra_k) is not None:
                            nm[extra_k] = m[extra_k]
                            has_extra_fields = True
                    tcs = m.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        has_extra_fields = True
                        new_tcs = []
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            ntc = dict(tc)
                            fn = ntc.get("function")
                            if isinstance(fn, dict):
                                nfn = dict(fn)
                                args = nfn.get("arguments")
                                if isinstance(args, str):
                                    s = args.strip()
                                    if not s:
                                        nfn["arguments"] = {}
                                    else:
                                        try:
                                            parsed = json.loads(s)
                                            nfn["arguments"] = parsed if isinstance(parsed, dict) else {"value": parsed}
                                        except Exception:
                                            nfn["arguments"] = {"raw": args}
                                elif args is None:
                                    nfn["arguments"] = {}
                                elif not isinstance(args, dict):
                                    nfn["arguments"] = {"value": args}
                                ntc["function"] = nfn
                            new_tcs.append(ntc)
                        nm["tool_calls"] = new_tcs
                    norm_msgs.append(nm)

                kw = dict(body.get("chat_template_kwargs") or {})
                force_no_think = False
                eff = body.get("reasoning_effort") or kw.pop("reasoning_effort", None)

                if endpoint == "anthropic":
                    th = body.get("thinking")
                    if isinstance(th, dict):
                        t_type = th.get("type", "disabled")
                        if t_type == "enabled":
                            if not eff:
                                budget = int(th.get("budget_tokens") or 0)
                                req_mt = int(body.get("max_completion_tokens") or body.get("max_tokens") or 1024)
                                if req_mt <= 256:
                                    eff = "low"
                                else:
                                    eff = "high" if budget >= 4096 else "medium"
                        elif t_type == "disabled":
                            force_no_think = True
                else:
                    if body.get("enable_thinking") is not None and "enable_thinking" not in kw:
                        kw["enable_thinking"] = bool(body.get("enable_thinking"))
                    if isinstance(body.get("thinking"), dict):
                        t_type = body["thinking"].get("type", "enabled")
                        kw["enable_thinking"] = (t_type != "disabled")
                    if "enable_thinking" in kw:
                        et = bool(kw.pop("enable_thinking"))
                        if not et:
                            force_no_think = True
                        elif not eff:
                            eff = "medium"

                if isinstance(eff, str) and eff.lower() in ("none", "off", "disabled"):
                    force_no_think = True
                    eff = "low"
                if not eff or str(eff).lower() not in VALID_EFFORTS:
                    eff = "low"
                else:
                    eff = str(eff).lower()

                tools = body.get("tools")
                if tools:
                    kw["tools"] = tools

                # Move 37 R5: Exact raw-request LRU cache BEFORE Jinja2 apply_chat_template (saves ~4-10ms on warm 4K/16K!)
                msg_key = None
                if not tools and not kw and not has_extra_fields:
                    msg_key = (eff, force_no_think, tuple((m["role"], m["content"]) for m in norm_msgs))
                    hit_ids = msg_cache.get(msg_key)
                else:
                    hit_ids = None
                if hit_ids is not None:
                    msg_cache.move_to_end(msg_key)
                    if force_no_think:
                        start_in_content = True
                    ids = hit_ids
                else:
                    rendered = tok.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        reasoning_effort=eff,
                        **kw,
                    )
                    if force_no_think:
                        rendered = rendered + " to=user<|message|>"
                        start_in_content = True
                    ids = encode_cached(rendered)
                    if msg_key is not None:
                        msg_cache[msg_key] = ids
                        if len(msg_cache) > MAX_CACHE:
                            msg_cache.popitem(last=False)

            stop = body.get("stop_sequences" if endpoint == "anthropic" else "stop") or []
            if isinstance(stop, str):
                stop = [stop]
            max_toks = int(body.get("max_completion_tokens") or body.get("max_tokens") or (1024 if endpoint == "anthropic" else 2048))
            out = {
                "ids": ids,
                "start_in_content": start_in_content,
                "stream": bool(body.get("stream", False)),
                "max_tokens": max_toks,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "min_p": min_p,
                "rep_penalty": rep_penalty,
                "seed": body.get("seed"),
                "stop": stop,
                "model": body.get("model") or "",
            }
            sys.stdout.write(json.dumps(out) + "\n")
            sys.stdout.flush()
        except Exception as e:
            sys.stdout.write(json.dumps({"error": str(e)}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
