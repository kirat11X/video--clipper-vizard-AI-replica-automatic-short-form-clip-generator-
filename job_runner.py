"""Runs an analysis or render job in the background for the UI.

    python job_runner.py analyze --workspace W --config cfg.json
    python job_runner.py render  --workspace W --config cfg.json

Progress is written to <workspace>/job_status.json (polled by the UI) and all output goes to
stdout, which the UI redirects to <workspace>/job.log.
"""
import argparse
import datetime
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import clip_engine as ce

PY = sys.executable
ROOT = ce.ROOT


class Job:
    def __init__(self, ws, kind, steps):
        self.ws = Path(ws)
        self.status_file, _ = ce.job_paths(self.ws)
        self.state = {
            "kind": kind, "state": "running", "pid": os.getpid(),
            "started": time.time(), "finished": None, "message": "",
            "progress": 0.0,
            "steps": [{"id": sid, "label": label, "state": "pending", "note": ""} for sid, label in steps],
        }
        self.child = None
        self.write()

    def write(self):
        ce.save_json(self.status_file, self.state)

    def step(self, sid):
        return next(s for s in self.state["steps"] if s["id"] == sid)

    def set_step(self, sid, state, note=""):
        s = self.step(sid)
        s["state"], s["note"] = state, note
        done = sum(1 for x in self.state["steps"] if x["state"] in ("done", "skipped"))
        self.state["progress"] = done / max(1, len(self.state["steps"]))
        self.write()

    def finish(self, state, message=""):
        self.state.update(state=state, message=message, finished=time.time())
        if state == "done":
            self.state["progress"] = 1.0
        self.write()

    def run(self, cmd, sid=None):
        """Run a child process, tee its output to the log, and parse 'PROGRESS i/n' lines."""
        print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
        self.child = subprocess.Popen(
            [str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        pat = re.compile(rb"PROGRESS (\d+)/(\d+)")
        for raw in iter(self.child.stdout.readline, b""):
            sys.stdout.buffer.write(raw)
            sys.stdout.buffer.flush()
            m = pat.search(raw)
            if m and sid:
                i, n = int(m.group(1)), max(1, int(m.group(2)))
                done = sum(1 for x in self.state["steps"] if x["state"] in ("done", "skipped"))
                self.state["progress"] = min(1.0, (done + (i / n)) / max(1, len(self.state["steps"])))
                self.step(sid)["note"] = f"{i}/{n} clips"
                self.write()
        code = self.child.wait()
        self.child = None
        return code


def analyze(job, ws, cfg):
    src = cfg.get("source", {"type": "existing"})
    force = set(cfg.get("force", []))
    run_hooks = cfg.get("hooks", False)
    ran = set()

    def should_run(sid):
        if sid in force or not ce._step_done(ws, sid):
            return True
        return any(dep in ran for dep in ce.STEP_DEPS[sid])

    commands = {
        "ingest": lambda: [PY, "video_ingestion.py", "--workspace", ws,
                           *(["--file", src["path"]] if src["type"] == "file" else ["--url", src["url"]]),
                           *(["--max-height", src["max_height"]] if src.get("max_height") else [])],
        "transcribe": lambda: [PY, "audio_transcription.py", "--workspace", ws,
                               "--model", cfg.get("whisper_model", "large-v3"),
                               "--device", cfg.get("device", "auto"),
                               *(["--language", cfg["language"]] if cfg.get("language") else [])],
        "audio": lambda: [PY, "audio_analysis.py", "--workspace", ws,
                          "--vol-weight", cfg.get("vol_weight", 0.6), "--pitch-weight", 1 - cfg.get("vol_weight", 0.6)],
        "text": lambda: [PY, "text_analysis.py", "--workspace", ws],
        "visual": lambda: [PY, "visual_analysis.py", "--workspace", ws],
        "hooks": lambda: [PY, "hook_detector.py", "--workspace", ws],
    }

    for sid, (label, _) in ce.ANALYZE_STEPS.items():
        if sid == "ingest" and src["type"] == "existing":
            if ce.find_video(ws) is None:
                raise RuntimeError("This project has no video yet. Upload a file or paste a URL.")
            job.set_step(sid, "skipped", "using the video already in the project")
            continue
        if sid == "hooks" and not run_hooks:
            job.set_step(sid, "skipped", "disabled")
            continue
        if not should_run(sid):
            job.set_step(sid, "skipped", "already done")
            continue

        job.set_step(sid, "running")
        if sid == "signals":
            # Same merge the CLI orchestrator does, run in-process.
            import run_pipeline
            try:
                run_pipeline.PipelineOrchestrator(str(ws)).convert_json_to_signals_csv()
            except SystemExit:
                job.set_step(sid, "failed", "missing audio/transcript data")
                raise RuntimeError("Could not build candidate windows (missing audio or transcript data).")
        else:
            code = job.run(commands[sid](), sid)
            if code != 0:
                job.set_step(sid, "failed", f"exit code {code}")
                raise RuntimeError(f"Step '{sid}' failed (exit code {code}). See the log.")
        if not ce._step_done(ws, sid) and sid != "hooks":
            job.set_step(sid, "failed", "no output produced")
            raise RuntimeError(f"Step '{sid}' finished without producing its output. See the log.")
        ran.add(sid)
        job.set_step(sid, "done")


def render(job, ws, cfg):
    job.set_step("render", "running")
    out_dir = Path(cfg["out_dir"])
    code = job.run([PY, "video_renderer.py", "--workspace", ws, "--clips", cfg["clips"],
                    "--options", cfg["options"], "--out-dir", out_dir], "render")
    if code != 0:
        job.set_step("render", "failed", "no clips were rendered")
        raise RuntimeError("Rendering failed. See the log.")
    job.set_step("render", "done", f"saved to {out_dir.name}")


def full(job, ws, cfg):
    """End-to-end autonomous pipeline: Ingest -> Transcribe -> Analyze -> Rank -> Render."""
    import pandas as pd
    from video_renderer import DEFAULT_OPTIONS

    # 1. Run all analyze steps (ingest, transcribe, audio, text, visual, hooks, signals)
    analyze(job, ws, cfg)

    # 2. Score & select clips
    job.set_step("rank", "running")
    sig = ws / "signals.csv"
    if not sig.exists():
        job.set_step("rank", "failed", "signals.csv missing")
        raise RuntimeError("Candidate signals could not be generated.")

    preset = cfg.get("preset", "podcast")
    platform = cfg.get("platform", "shorts")
    max_clips = int(cfg.get("max_clips", 3))

    weights = ce.preset_weights(preset)
    min_score = ce.default_min_score(preset) if preset in ce.genre_names() else 0.25
    min_len, max_len = ce.platform_defaults(platform)

    scoring_settings = {
        "preset": preset,
        "platform": platform,
        "weights": weights,
        "min_score": float(cfg.get("min_score", min_score)),
        "min_len": float(cfg.get("min_len", min_len)),
        "max_len": float(cfg.get("max_len", max_len)),
        "min_spacing": float(cfg.get("min_spacing", 20.0)),
        "max_clips": max_clips,
        "allow_overlap": False,
        "platform_bias": True,
    }

    windows = ce.read_windows(str(sig))
    pool = ce.score_candidates(windows, scoring_settings)
    picks = ce.select_clips(pool, scoring_settings)

    # Fallback if no clips passed cutoff: pick top N moments so user always gets output
    if not picks and pool:
        sorted_pool = sorted(pool, key=lambda w: w.get("score", 0), reverse=True)
        fallback = []
        for cand in sorted_pool:
            if not any(abs(cand["start"] - f["start"]) < 15.0 for f in fallback):
                fallback.append(cand)
            if len(fallback) >= max_clips:
                break
        picks = fallback

    if not picks and windows:
        fallback_settings = {**scoring_settings, "min_len": 5.0, "max_len": 90.0, "min_score": 0.0}
        pool = ce.score_candidates(windows, fallback_settings)
        sorted_pool = sorted(pool, key=lambda w: w.get("score", 0), reverse=True)
        fallback = []
        for cand in sorted_pool:
            if not any(abs(cand["start"] - f["start"]) < 15.0 for f in fallback):
                fallback.append(cand)
            if len(fallback) >= max_clips:
                break
        picks = fallback

    if not picks:
        job.set_step("rank", "failed", "No candidate clips found")
        raise RuntimeError("No candidate moments found in the video.")

    final_clips = []
    for i, p in enumerate(picks):
        final_clips.append({
            "keep": True,
            "start": round(p["start"], 2),
            "end": round(p["end"], 2),
            "name": f"clip_{i+1}",
            "score": round(p.get("score", 0.0), 2),
        })

    df_final = pd.DataFrame(final_clips)
    ce.save_final_clips(ws, df_final)
    ce.save_json(ws / "suggested_clips.json", [{"start": c["start"], "end": c["end"], "score": c["score"]} for c in final_clips])
    job.set_step("rank", "done", f"selected {len(final_clips)} top clip(s)")

    # 3. Render shorts
    job.set_step("render", "running")
    run_dir = ws / "shorts" / f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    render_opts = {**DEFAULT_OPTIONS, **cfg.get("render", {})}
    ce.save_json(ws / "render_options.json", render_opts)
    ce.save_json(ws / "render_clips.json", final_clips)

    code = job.run([PY, "video_renderer.py", "--workspace", str(ws), "--clips", str(ws / "render_clips.json"),
                    "--options", str(ws / "render_options.json"), "--out-dir", str(run_dir)], "render")
    if code != 0:
        job.set_step("render", "failed", "rendering process failed")
        raise RuntimeError("Video rendering failed. Check job.log for details.")

    job.set_step("render", "done", f"saved {len(final_clips)} shorts to {run_dir.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["analyze", "render", "full"])
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    ws = Path(args.workspace).resolve()
    cfg = ce.load_json(args.config, {})
    if args.kind == "analyze":
        steps = [(sid, label) for sid, (label, _) in ce.ANALYZE_STEPS.items()]
    elif args.kind == "render":
        steps = [("render", "Render clips")]
    else:  # full
        steps = [(sid, label) for sid, (label, _) in ce.ANALYZE_STEPS.items()] + [
            ("rank", "Score & select best clips"),
            ("render", "Render vertical shorts"),
        ]
    job = Job(ws, args.kind, steps)

    def on_term(signum, frame):
        if job.child is not None:
            job.child.terminate()
        job.finish("cancelled", "Cancelled by user.")
        os._exit(143)

    signal.signal(signal.SIGTERM, on_term)

    print(f"[{datetime.datetime.now():%H:%M:%S}] {args.kind} job started in {ws}", flush=True)
    try:
        if args.kind == "analyze":
            analyze(job, ws, cfg)
        elif args.kind == "render":
            render(job, ws, cfg)
        elif args.kind == "full":
            full(job, ws, cfg)
    except Exception as e:  # noqa: BLE001 - surfaced to the UI
        print(f"\n❌ {e}", flush=True)
        job.finish("failed", str(e))
        sys.exit(1)
    print(f"\n✅ {args.kind} job finished", flush=True)
    job.finish("done", "Finished.")


if __name__ == "__main__":
    main()
