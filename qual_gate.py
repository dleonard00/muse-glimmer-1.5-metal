#!/usr/bin/env python3
"""Full Live HTTP Qualification Gate for muse-glimmer-1.5-metal (port 8128)."""
import argparse
import asyncio
import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
import httpx

PROMPTS_6 = [
    ("code_lru",  "Write a clean, thread-safe LRU cache in Python with get, put, and O(1) eviction. Return concise code only."),
    ("prose_sys", "Explain the key architectural differences between sliding-window attention and global NoPE attention in long-context transformers in two concise paragraphs."),
    ("json_cfg",  "Output a valid JSON object describing a 3-node GPU cluster with fields host, gpu_cores, memory_gib, and interconnect_gbps."),
    ("math_24",   "Solve step by step: If 3x + 7 = 28 and 2y - x = 15, what is x*y + y^2?"),
    ("sql_opt",   "Write an optimized PostgreSQL query using a CTE and window function to find the top 3 customers by total spend per region in 2026."),
    ("logic_5",   "Five engineers sit in a row: Alice is left of Bob, Carol is at an end, Dave is between Bob and Eve. Give one valid ordering from left to right and verify every constraint."),
]


def get_swap_used_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)M", out)
    return float(m.group(1)) if m else 0.0


def get_server_rss_gib(port: int) -> float:
    try:
        pids = subprocess.check_output(["lsof", "-t", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"], text=True).strip().splitlines()
        if not pids:
            return 0.0
        rss_kb = int(subprocess.check_output(["ps", "-o", "rss=", "-p", pids[0].strip()], text=True).strip())
        return rss_kb / (1024.0 * 1024.0)
    except Exception:
        return 0.0


async def stream_openai_chat(client: httpx.AsyncClient, url: str, messages, max_tokens=256,
                             temperature=0.0, top_p=None, top_k=None, seed=42,
                             reasoning_effort="low", enable_thinking=None):
    payload = {
        "model": "muse-glimmer-1.5-30b-metal",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": True,
    }
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if enable_thinking is not None:
        payload["enable_thinking"] = enable_thinking
    if top_p is not None:
        payload["top_p"] = top_p
    if top_k is not None:
        payload["top_k"] = top_k

    t0 = time.perf_counter()
    t_first = None
    content = []
    reasoning = []
    usage = {}
    finish_reason = None

    async with client.stream("POST", f"{url}/v1/chat/completions", json=payload, timeout=300.0) as r:
        r.raise_for_status()
        async for line in r.aiter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            delta = ch.get("delta") or {}
            if delta.get("reasoning_content"):
                if t_first is None:
                    t_first = time.perf_counter()
                reasoning.append(delta["reasoning_content"])
            if delta.get("content"):
                if t_first is None:
                    t_first = time.perf_counter()
                content.append(delta["content"])
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    t1 = time.perf_counter()
    wall_s = t1 - t0
    ttft_s = (t_first - t0) if t_first is not None else wall_s
    dec_s = max(t1 - (t_first or t0), 1e-6)
    pt = int(usage.get("prompt_tokens", 0))
    gt = int(usage.get("completion_tokens", 0))
    ct = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    dec_tps = max(gt - 1, 0) / dec_s if gt > 1 else (gt / max(wall_s, 1e-6))
    e2e_tps = gt / max(wall_s, 1e-6)
    pf_tps = (pt - ct) / max(ttft_s, 1e-6) if pt > ct else 0.0
    return {
        "prompt_tokens": pt,
        "cached_tokens": ct,
        "gen_tokens": gt,
        "ttft_ms": ttft_s * 1000.0,
        "wall_s": wall_s,
        "dec_s": dec_s,
        "dec_tps": dec_tps,
        "e2e_tps": e2e_tps,
        "pf_tps": pf_tps,
        "content": "".join(content),
        "reasoning": "".join(reasoning),
        "finish_reason": finish_reason,
    }


def make_haystack(target_words: int, needle: str, frac: float) -> str:
    filler = (
        "Distributed systems telemetry archive entry: node storage latency remained steady across "
        "regional clusters while background compaction jobs rebalanced immutable log segments and "
        "verified cryptographic checksums without interrupting active client streams. "
    )
    chunks = []
    words = 0
    while words < target_words:
        chunks.append(f"[LOG-{len(chunks):04d}] " + filler)
        words += 28
    idx = max(1, min(len(chunks) - 1, int(len(chunks) * frac)))
    chunks.insert(idx, f"\nARCHIVE ENTRY: The assigned project tracking code is {needle}.\n")
    return "\n".join(chunks)


async def run_qual(port: int, out_json: str, max_tokens: int, skip_c1_t1: bool, cold_start_s: float = 0.0):
    url = f"http://127.0.0.1:{port}"
    swap0 = get_swap_used_mb()
    res = {"port": port, "url": url, "cold_start_s": round(cold_start_s, 2)}

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=16, max_keepalive_connections=16)) as client:
        h0 = (await client.get(f"{url}/health", timeout=10.0)).json()
        m0 = (await client.get(f"{url}/v1/models", timeout=10.0)).json()
        res["health_start"] = h0
        res["models_ok"] = len(m0.get("data", [])) >= 1
        print(f"[qual] Health: {h0}")

        # Golden check
        g_res = await stream_openai_chat(
            client, url, [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            max_tokens=128, temperature=0.0, reasoning_effort="low"
        )
        golden_ok = ("391" in g_res["content"]) and (len(g_res["reasoning"]) > 0) and ("<|message|>" not in g_res["content"])
        res["golden"] = {
            "pass": golden_ok,
            "content": g_res["content"],
            "reasoning_len": len(g_res["reasoning"]),
            "gen_tokens": g_res["gen_tokens"],
            "dec_tps": round(g_res["dec_tps"], 2),
        }
        print(f"[qual] Golden 17*23: pass={golden_ok} content={g_res['content']!r} reasoning_len={len(g_res['reasoning'])} dec={g_res['dec_tps']:.2f} tok/s")

        # Thinking OFF check
        nt_res = await stream_openai_chat(
            client, url, [{"role": "user", "content": "What is 17 * 23? Answer with just the number."}],
            max_tokens=32, temperature=0.0, enable_thinking=False
        )
        nothink_ok = ("391" in nt_res["content"]) and (len(nt_res["reasoning"]) == 0)
        res["thinking_off"] = {"pass": nothink_ok, "content": nt_res["content"], "reasoning_len": len(nt_res["reasoning"])}
        print(f"[qual] Thinking OFF: pass={nothink_ok} content={nt_res['content']!r} reasoning_len={len(nt_res['reasoning'])}")

        # Thinking MEDIUM check
        th_res = await stream_openai_chat(
            client, url, [{"role": "user", "content": "Solve step by step: How many trailing zeros are in 100! ?"}],
            max_tokens=256, temperature=0.0, reasoning_effort="medium"
        )
        think_ok = (len(th_res["reasoning"]) > 20) and ("<|message|>" not in th_res["content"]) and ("to=self" not in th_res["content"])
        res["thinking_med"] = {
            "pass": think_ok,
            "dec_tps": round(th_res["dec_tps"], 2),
            "gen_tokens": th_res["gen_tokens"],
            "reasoning_len": len(th_res["reasoning"]),
            "content_len": len(th_res["content"]),
        }
        print(f"[qual] Thinking MED: pass={think_ok} dec={th_res['dec_tps']:.2f} tok/s (reason={len(th_res['reasoning'])}c, content={len(th_res['content'])}c)")

        # c1 T=0.0 (6 prompts)
        c1_t0 = []
        c1_t0_map = {}
        for name, prompt in PROMPTS_6:
            r = await stream_openai_chat(
                client, url, [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.0, reasoning_effort="low"
            )
            c1_t0.append({
                "name": name,
                "prompt_tokens": r["prompt_tokens"],
                "gen_tokens": r["gen_tokens"],
                "ttft_ms": round(r["ttft_ms"], 1),
                "dec_tps": round(r["dec_tps"], 2),
                "e2e_tps": round(r["e2e_tps"], 2),
            })
            c1_t0_map[name] = (r["reasoning"], r["content"])
            print(f"[qual] c1 T=0 {name:10s}: dec={r['dec_tps']:6.2f} tok/s  e2e={r['e2e_tps']:6.2f}  ttft={r['ttft_ms']:6.1f}ms  gen={r['gen_tokens']}")
        t0_decs = [x["dec_tps"] for x in c1_t0]
        res["c1_t0"] = {
            "med_dec_tps": round(statistics.median(t0_decs), 2),
            "peak_dec_tps": round(max(t0_decs), 2),
            "min_dec_tps": round(min(t0_decs), 2),
            "prompts": c1_t0,
        }
        print(f"[qual] ==> c1 T=0 SUMMARY: med={res['c1_t0']['med_dec_tps']} tok/s | peak={res['c1_t0']['peak_dec_tps']} | min={res['c1_t0']['min_dec_tps']}")

        # c1 T=0.6 (6 prompts)
        c1_t06 = []
        for idx, (name, prompt) in enumerate(PROMPTS_6):
            r = await stream_openai_chat(
                client, url, [{"role": "user", "content": prompt}],
                max_tokens=max_tokens, temperature=0.6, top_p=0.95, top_k=64, seed=100 + idx, reasoning_effort="low"
            )
            c1_t06.append({
                "name": name,
                "gen_tokens": r["gen_tokens"],
                "ttft_ms": round(r["ttft_ms"], 1),
                "dec_tps": round(r["dec_tps"], 2),
            })
            print(f"[qual] c1 T=0.6 {name:10s}: dec={r['dec_tps']:6.2f} tok/s  ttft={r['ttft_ms']:6.1f}ms  gen={r['gen_tokens']}")
        t06_decs = [x["dec_tps"] for x in c1_t06]
        res["c1_t06"] = {
            "med_dec_tps": round(statistics.median(t06_decs), 2),
            "peak_dec_tps": round(max(t06_decs), 2),
            "prompts": c1_t06,
        }
        print(f"[qual] ==> c1 T=0.6 SUMMARY: med={res['c1_t06']['med_dec_tps']} tok/s | peak={res['c1_t06']['peak_dec_tps']}")

        if not skip_c1_t1:
            t1_decs = []
            for idx, (name, prompt) in enumerate(PROMPTS_6[:2]):
                r = await stream_openai_chat(
                    client, url, [{"role": "user", "content": prompt}],
                    max_tokens=max_tokens, temperature=1.0, top_p=0.95, top_k=64, seed=200 + idx, reasoning_effort="low"
                )
                t1_decs.append(round(r["dec_tps"], 2))
            res["c1_t10"] = {"med_dec_tps": round(statistics.median(t1_decs), 2), "decs": t1_decs}
            print(f"[qual] ==> c1 T=1.0 SUMMARY: med={res['c1_t10']['med_dec_tps']} tok/s ({t1_decs})")

        # c4 Concurrent T=0.0 (bit-exact c1 == c4 parity)
        t_c4_0 = time.perf_counter()
        c4_outs = await asyncio.gather(*[
            stream_openai_chat(client, url, [{"role": "user", "content": p}],
                               max_tokens=max_tokens, temperature=0.0, reasoning_effort="low")
            for _, p in PROMPTS_6[:4]
        ])
        c4_wall = time.perf_counter() - t_c4_0
        c4_tot_toks = sum(x["gen_tokens"] for x in c4_outs)
        c4_agg_e2e = c4_tot_toks / max(c4_wall, 1e-6)
        c4_sum_dec = sum(x["dec_tps"] for x in c4_outs)
        c4_exact = 0
        for (name, _), out in zip(PROMPTS_6[:4], c4_outs):
            ref_r, ref_c = c1_t0_map[name]
            if out["reasoning"] == ref_r and out["content"] == ref_c:
                c4_exact += 1
            else:
                print(f"[qual] WARNING c4 parity diff on {name}: len_r {len(out['reasoning'])} vs {len(ref_r)}, len_c {len(out['content'])} vs {len(ref_c)}")
        res["c4_t0"] = {
            "agg_e2e_tps": round(c4_agg_e2e, 2),
            "sum_dec_tps": round(c4_sum_dec, 2),
            "wall_s": round(c4_wall, 2),
            "total_tokens": c4_tot_toks,
            "exact_parity": f"{c4_exact}/4",
            "per_stream_dec": [round(x["dec_tps"], 2) for x in c4_outs],
        }
        print(f"[qual] ==> c4 T=0: agg_e2e={c4_agg_e2e:.2f} tok/s | sum_dec={c4_sum_dec:.2f} tok/s | exact_c1_c4={c4_exact}/4")

        # c4 Concurrent T=0.6
        t_c4_6 = time.perf_counter()
        c4_outs6 = await asyncio.gather(*[
            stream_openai_chat(client, url, [{"role": "user", "content": p}],
                               max_tokens=max_tokens, temperature=0.6, top_p=0.95, top_k=64, seed=300 + i, reasoning_effort="low")
            for i, (_, p) in enumerate(PROMPTS_6[:4])
        ])
        c4_wall6 = time.perf_counter() - t_c4_6
        c4_tot6 = sum(x["gen_tokens"] for x in c4_outs6)
        res["c4_t06"] = {
            "agg_e2e_tps": round(c4_tot6 / max(c4_wall6, 1e-6), 2),
            "sum_dec_tps": round(sum(x["dec_tps"] for x in c4_outs6), 2),
            "wall_s": round(c4_wall6, 2),
            "total_tokens": c4_tot6,
            "per_stream_dec": [round(x["dec_tps"], 2) for x in c4_outs6],
        }
        print(f"[qual] ==> c4 T=0.6: agg_e2e={res['c4_t06']['agg_e2e_tps']:.2f} tok/s | sum_dec={res['c4_t06']['sum_dec_tps']:.2f} tok/s")

        # 4K Cold & Warm Prefix Cache
        hay_4k = make_haystack(2400, "ALPHA-4096-GLIMMER", 0.5)
        msg_4k = [{"role": "user", "content": hay_4k + "\n\nWhat is the assigned project tracking code mentioned in the archive entry above? Reply with just the code."}]
        r4_cold = await stream_openai_chat(client, url, msg_4k, max_tokens=192, temperature=0.0, reasoning_effort="low")
        r4_warm = await stream_openai_chat(client, url, msg_4k, max_tokens=192, temperature=0.0, reasoning_effort="low")
        n4_ok = ("ALPHA-4096-GLIMMER" in r4_cold["content"]) and ("ALPHA-4096-GLIMMER" in r4_warm["content"])
        res["ctx_4k"] = {
            "prompt_tokens": r4_cold["prompt_tokens"],
            "cold_ttft_ms": round(r4_cold["ttft_ms"], 1),
            "cold_pf_tps": round(r4_cold["prompt_tokens"] / max(r4_cold["ttft_ms"] / 1000.0, 1e-6), 1),
            "warm_ttft_ms": round(r4_warm["ttft_ms"], 1),
            "warm_cached_tokens": r4_warm["cached_tokens"],
            "warm_speedup": round(r4_cold["ttft_ms"] / max(r4_warm["ttft_ms"], 1e-3), 2),
            "needle_pass": n4_ok,
        }
        print(f"[qual] 4K ({r4_cold['prompt_tokens']} tok): cold={res['ctx_4k']['cold_pf_tps']} tok/s ({res['ctx_4k']['cold_ttft_ms']}ms) | warm={res['ctx_4k']['warm_ttft_ms']}ms (cached={r4_warm['cached_tokens']}, {res['ctx_4k']['warm_speedup']}x) | needle={n4_ok}")

        # 16K Cold & Warm + 3/3 Needle PASS
        needles_16k = [
            ("start", 0.15, "GLIMMER-7429-OMEGA"),
            ("mid",   0.50, "SAPPHIRE-9183-DELTA"),
            ("end",   0.85, "QUARTZ-4051-SIGMA"),
        ]
        n16_passes = 0
        ctx16_cold = None
        ctx16_warm = None
        for pos_name, frac, code in needles_16k:
            hay_16k = make_haystack(9600, code, frac)
            msg_16k = [{"role": "user", "content": hay_16k + "\n\nWhat is the assigned project tracking code mentioned in the archive entry above? Reply with just the code."}]
            rc = await stream_openai_chat(client, url, msg_16k, max_tokens=192, temperature=0.0, reasoning_effort="low")
            ok_c = (code in rc["content"])
            if pos_name == "mid":
                rw = await stream_openai_chat(client, url, msg_16k, max_tokens=192, temperature=0.0, reasoning_effort="low")
                ok_c = ok_c and (code in rw["content"])
                ctx16_cold = rc
                ctx16_warm = rw
            if ok_c:
                n16_passes += 1
            print(f"[qual] 16K needle [{pos_name:5s}] ({rc['prompt_tokens']} tok): pass={ok_c} cold_pf={rc['prompt_tokens']/(rc['ttft_ms']/1000.0):.1f} tok/s ({rc['ttft_ms']:.1f}ms) got={rc['content'][:60]!r}")

        res["ctx_16k"] = {
            "prompt_tokens": ctx16_cold["prompt_tokens"],
            "cold_ttft_ms": round(ctx16_cold["ttft_ms"], 1),
            "cold_pf_tps": round(ctx16_cold["prompt_tokens"] / max(ctx16_cold["ttft_ms"] / 1000.0, 1e-6), 1),
            "warm_ttft_ms": round(ctx16_warm["ttft_ms"], 1),
            "warm_cached_tokens": ctx16_warm["cached_tokens"],
            "warm_speedup": round(ctx16_cold["ttft_ms"] / max(ctx16_warm["ttft_ms"], 1e-3), 2),
            "needle_3of3": f"{n16_passes}/3",
            "needle_pass": (n16_passes == 3),
        }
        print(f"[qual] ==> 16K SUMMARY: cold={res['ctx_16k']['cold_pf_tps']} tok/s | warm={res['ctx_16k']['warm_ttft_ms']}ms ({res['ctx_16k']['warm_speedup']}x, cached={ctx16_warm['cached_tokens']}) | needles={n16_passes}/3")

        # Anthropic /v1/messages (NS + SSE)
        ant_ns_r = await client.post(f"{url}/v1/messages", json={
            "model": "muse-glimmer-1.5-30b-metal",
            "max_tokens": 128,
            "temperature": 0.0,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [{"role": "user", "content": "What is 19 * 21? Answer with just the number."}],
        }, timeout=120.0)
        ant_ns_r.raise_for_status()
        ant_ns = ant_ns_r.json()
        ant_ns_types = [b.get("type") for b in ant_ns.get("content", [])]
        ant_ns_text = "".join(b.get("text", "") for b in ant_ns.get("content", []) if b.get("type") == "text")
        ant_ns_ok = ("399" in ant_ns_text) and ("thinking" in ant_ns_types) and ("text" in ant_ns_types)

        ant_sse_events = []
        ant_sse_text = []
        ant_sse_think = []
        async with client.stream("POST", f"{url}/v1/messages", json={
            "model": "muse-glimmer-1.5-30b-metal",
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": True,
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "messages": [{"role": "user", "content": "What is 19 * 21? Answer with just the number."}],
        }, timeout=120.0) as sr:
            sr.raise_for_status()
            async for line in sr.aiter_lines():
                if line.startswith("event: "):
                    ant_sse_events.append(line[7:].strip())
                elif line.startswith("data: "):
                    d = json.loads(line[6:])
                    if d.get("type") == "content_block_delta":
                        dl = d.get("delta") or {}
                        if dl.get("type") == "text_delta":
                            ant_sse_text.append(dl.get("text", ""))
                        elif dl.get("type") == "thinking_delta":
                            ant_sse_think.append(dl.get("thinking", ""))
        ant_sse_ok = (
            "message_start" in ant_sse_events
            and "message_stop" in ant_sse_events
            and "399" in "".join(ant_sse_text)
            and len("".join(ant_sse_think)) > 0
        )
        res["anthropic"] = {
            "ns_pass": ant_ns_ok,
            "sse_pass": ant_sse_ok,
            "ns_types": ant_ns_types,
            "ns_text": ant_ns_text[:40],
            "sse_text": "".join(ant_sse_text)[:40],
        }
        print(f"[qual] Anthropic /v1/messages: NS={ant_ns_ok} ({ant_ns_types}, {ant_ns_text!r}) | SSE={ant_sse_ok} ({''.join(ant_sse_text)!r})")

        # OpenAI /v1/completions sanity
        comp_r = await client.post(f"{url}/v1/completions", json={
            "model": "muse-glimmer-1.5-30b-metal",
            "prompt": "The capital of France is",
            "max_tokens": 16,
            "temperature": 0.0,
        }, timeout=60.0)
        comp_r.raise_for_status()
        comp_txt = comp_r.json()["choices"][0]["text"]
        comp_ok = "Paris" in comp_txt
        res["completions"] = {"pass": comp_ok, "text": comp_txt[:40]}
        print(f"[qual] /v1/completions: pass={comp_ok} text={comp_txt!r}")

        h1 = (await client.get(f"{url}/health", timeout=10.0)).json()
        res["health_end"] = h1
        res["rss_gib"] = round(get_server_rss_gib(port), 2)
        res["swap_delta_mb"] = round(max(0.0, get_swap_used_mb() - swap0), 2)

        all_pass = all([
            res["models_ok"],
            golden_ok,
            nothink_ok,
            think_ok,
            c4_exact == 4,
            n4_ok,
            n16_passes == 3,
            ant_ns_ok,
            ant_sse_ok,
            comp_ok,
            res["swap_delta_mb"] == 0.0,
            res["rss_gib"] < 100.0,
        ])
        res["ALL_PASS"] = all_pass
        print(f"\n[qual] ==============================================")
        print(f"[qual] RSS={res['rss_gib']:.2f} GiB | swap_delta={res['swap_delta_mb']:.2f} MB | DFlash2={h1.get('dflash2')}")
        print(f"[qual] ALL_PASS = {all_pass}")
        print(f"[qual] ==============================================")

        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2))
            print(f"[qual] Wrote {out_json}")
        return all_pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8128)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--skip-t1", action="store_true")
    ap.add_argument("--cold-start", type=float, default=0.0)
    args = ap.parse_args()
    ok = asyncio.run(run_qual(args.port, args.out, args.max_tokens, args.skip_t1, args.cold_start))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
