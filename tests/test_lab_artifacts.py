"""Comprehensive tests for VME-1.0 Lab Artifacts, Offline H100 Method A, HF Exports & Figures."""

from __future__ import annotations

import ast
import asyncio
import hashlib
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import pytest
import torch

from architecture.modeling_gemma4_loop import (
    Gemma4LoopConfig,
    Gemma4LoopForConditionalGeneration,
    SyntheticGemma4Config,
    SyntheticGemma4ForConditionalGeneration,
    inspect_gemma4_layout,
    smoke_test_step0,
)
from architecture.modeling_vme_loop import VME1LoopConfig
from data_factory.council_3_teachers import (
    CouncilOfThreeTeachers,
    TeacherEndpoint,
    load_teacher3_offline_cache,
    run_council_pipeline,
)
from data_factory.export_hf_datasets import (
    EVAL_DATASET_REPO,
    STEM_DATASET_REPO,
    export_all_hf_datasets,
)
from data_factory.offline_teacher3_h100 import (
    OfflineGenerateConfig,
    run_offline_generate,
    run_verify_compression,
)
from eval.ablation_pass1_vs_pass2 import AblationSampleResult, compute_ablation_summary
from eval.plot_ablation_figures import (
    load_pareto_series,
    plot_fig1_pareto_vmlu_vmmu,
    plot_fig2_pass2_error_correction,
    plot_fig3_vn_sovereignty_eval,
)
from eval.run_stage_gate import StageGateMetrics, evaluate_stage_gate_rules

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gemma4_loop_smoke_test_and_cli() -> None:
    report = smoke_test_step0(seed=42)
    assert report["passed"] is True
    assert report["abs_loss_diff"] == pytest.approx(0.0, abs=1e-6)
    assert report["max_logit_abs_diff"] == pytest.approx(0.0, abs=1e-6)
    assert report["kv_cache_invariance"]["passed"] is True
    assert report["kv_cache_invariance"]["kv_cache_len_pass1"] == 14
    assert report["kv_cache_invariance"]["kv_cache_len_pass2"] == 14
    assert report["alpha_grad"] > 0.0
    assert report["adaptive_gate_routing_verified"] is True

    proc = subprocess.run(
        [sys.executable, "-m", "architecture.modeling_gemma4_loop", "--smoke-test"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_report = json.loads(proc.stdout)
    assert cli_report["passed"] is True
    assert cli_report["abs_loss_diff"] == pytest.approx(0.0, abs=1e-6)
    assert cli_report["alpha_grad"] > 0.0


def test_gemma4_loop_auto_avoid_shared_kv_and_auto_map_bundle(tmp_path: Path) -> None:
    cfg_with_larger_tail = {
        "text_config": {
            "num_hidden_layers": 48,
            "hidden_size": 64,
            "num_kv_shared_layers": 16,
        }
    }
    # Strict mode raises when 12-24-12 overlaps Shared KV tail starting at layer 32
    with pytest.raises(ValueError, match="cuts across the Shared KV Cache"):
        inspect_gemma4_layout(
            cfg_with_larger_tail,
            prelude_layers=12,
            core_layers=24,
            coda_layers=12,
            enforce_shared_kv_boundary=True,
            auto_avoid_shared_kv=False,
        )

    # Auto-avoidance shifts Core boundary down to 32 and assigns 16 tail layers to Coda
    adjusted = inspect_gemma4_layout(
        cfg_with_larger_tail,
        prelude_layers=12,
        core_layers=24,
        coda_layers=12,
        enforce_shared_kv_boundary=True,
        auto_avoid_shared_kv=True,
    )
    assert adjusted.core_respects_shared_kv_boundary is True
    assert adjusted.core_range == (12, 32)
    assert adjusted.coda_range == (32, 48)
    assert adjusted.auto_adjusted is True

    # Compatibility with VME1LoopConfig + HF auto_map bundle export
    syn_cfg = SyntheticGemma4Config(num_hidden_layers=8, num_kv_shared_layers=2, hidden_size=32, intermediate_size=64)
    base = SyntheticGemma4ForConditionalGeneration(syn_cfg)
    vme_cfg = VME1LoopConfig(prelude_layers=2, core_layers=4, coda_layers=2, alpha_init=0.25)
    model = Gemma4LoopForConditionalGeneration(base_model=base, loop_config=vme_cfg)

    bundle_dir = model.save_hf_auto_map_bundle(tmp_path / "hf_bundle")
    assert (bundle_dir / "modeling_gemma4_loop.py").exists()
    assert (bundle_dir / "config.json").exists()
    assert (bundle_dir / "vme_loop_modules.safetensors").exists() or (bundle_dir / "vme_loop_modules.pt").exists()

    loaded_cfg = Gemma4LoopConfig.from_json(bundle_dir / "config.json")
    assert loaded_cfg.auto_map["AutoModelForCausalLM"] == "modeling_gemma4_loop.Gemma4LoopForConditionalGeneration"

    gen_out = model.generate_text(torch.randint(1, 100, (1, 5)), max_new_tokens=3, num_loops=2)
    assert len(gen_out["generated_ids"]) == 3
    assert gen_out["kv_cache_seq_len"] == 7  # 5 prompt + 2 steps committed before last token


def test_offline_teacher3_h100_no_tunnels_resumable_and_compression(tmp_path: Path) -> None:
    script_text = (REPO_ROOT / "data_factory" / "offline_teacher3_h100.py").read_text(encoding="utf-8").lower()
    for forbidden in ("ngrok", "cloudflared", "ssh -r", "frpc", "localtunnel"):
        assert forbidden not in script_text, f"Forbidden tunnel reference '{forbidden}' found in offline H100 script!"

    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "teacher3_outputs.jsonl"
    prompts = [
        {"id": "stem-1", "subject": "toan", "prompt": "Giải x^2 - 9 = 0 với x > 0.", "require_json_rubric": True, "mock_answer": "3"},
        {"id": "stem-2", "subject": "vat_ly", "prompt": "Tính 2 + 3.", "require_json_rubric": True, "mock_answer": "5"},
        {"id": "social-no-rag", "subject": "lich_su", "prompt": "Nêu sự kiện năm 1945.", "rag_context": ""},
    ]
    prompts_path.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prompts) + "\n", encoding="utf-8")

    # Pre-seed stem-1 to verify resumable skip
    out_path.write_text(
        json.dumps(
            {
                "id": "stem-1",
                "teacher_slot": "TEACHER_3",
                "teacher_name": "gpt-oss-120b",
                "raw_text": '```json\n{"final_answer": "3", "steps": ["x=3"], "rubric_score_max": 1.0}\n```',
                "model": "openai/gpt-oss-120b",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    summary = run_offline_generate(
        OfflineGenerateConfig(
            prompts_path=prompts_path,
            output_path=out_path,
            dry_run_mock=True,
            batch_size=1,
        )
    )
    assert summary["skipped_existing"] == 1
    assert summary["skipped_ungrounded_social"] == 1
    assert summary["processed_new"] == 1

    rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 2
    assert {r["id"] for r in rows} == {"stem-1", "stem-2"}
    for r in rows:
        assert r["teacher_slot"] == "TEACHER_3"
        assert r["teacher_name"] == "gpt-oss-120b"
        assert r["model"] == "openai/gpt-oss-120b"
        assert "raw_text" in r and r["raw_text"]

    comp = run_verify_compression(precisions=["bf16", "fp8", "int4"], dry_run_mock=True)
    assert comp["mode"] == "dry_run_mock"
    assert len(comp["benchmarks"]) == 3
    by_prec = {b["precision"]: b for b in comp["benchmarks"]}
    assert by_prec["fp8"]["compression_ratio_vs_bf16"] == 2.0
    assert by_prec["int4"]["compression_ratio_vs_bf16"] == 4.0
    assert by_prec["bf16"]["eval_perplexity"] > 0.0


def test_council_offline_teacher3_merge_and_azure_foundry_headers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build offline Teacher 3 JSONL cache
    cache_path = tmp_path / "teacher3_outputs.jsonl"
    t3_text = (
        "<think>Ta có 1/2 = 0.5.</think>\n"
        '```json\n{"final_answer": "0.5", "steps": ["Chia 1 cho 2"], "rubric_score_max": 1.0}\n```'
    )
    cache_path.write_text(
        json.dumps(
            {
                "id": "q-merge-1",
                "teacher_slot": "TEACHER_3",
                "teacher_name": "gpt-oss-120b",
                "raw_text": t3_text,
                "model": "openai/gpt-oss-120b",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_cache = load_teacher3_offline_cache(cache_path)
    assert loaded_cache["q-merge-1"] == t3_text

    captured_requests: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append(
            {
                "url": str(request.url),
                "headers": dict(request.headers),
            }
        )
        host = request.url.host
        if "services.ai.azure.com" in host:
            content = '```json\n{"final_answer": "1/2", "steps": ["Phân số"], "rubric_score_max": 1.0}\n```'
        else:
            content = '```json\n{"final_answer": "99", "steps": ["Sai"], "rubric_score_max": 1.0}\n```'
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    teachers = [
        TeacherEndpoint(
            slot="TEACHER_1",
            name="DeepSeek-V4.1-Flash-1017",
            base_url="https://demo-foundry.services.ai.azure.com/openai/deployments/ds/chat/completions?api-version=2024-05-01-preview",
            api_key="azure-secret-key",
            model="DeepSeek-V4.1-Flash-1017",
            role="STEM",
        ),
        TeacherEndpoint(
            slot="TEACHER_2",
            name="Qwen4-35B-A3B",
            base_url="https://flamo.aisolofounder.dev/v1",
            api_key="qwen-secret-key",
            model="Qwen/Qwen4-35B-A3B",
            role="VI",
        ),
        TeacherEndpoint(
            slot="TEACHER_3",
            name="gpt-oss-120b",
            base_url="",
            api_key="",
            model="openai/gpt-oss-120b",
            role="Arbiter",
        ),
    ]

    council = CouncilOfThreeTeachers(teachers, teacher3_offline_cache=loaded_cache)

    async def _run():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            return await council.process_sample(
                client,
                {
                    "id": "q-merge-1",
                    "subject": "toan",
                    "prompt": "Tính 1/2 dưới dạng số thập phân.",
                    "require_json_rubric": True,
                },
            )

    decision = asyncio.run(_run())
    assert decision.accepted is True
    assert decision.votes_for_winner == 2  # TEACHER_1 ("1/2") + offline TEACHER_3 ("0.5")
    assert decision.winning_answer == "0.5"
    assert decision.winning_teacher == "gpt-oss-120b"

    # Exactly 2 HTTP calls were made (TEACHER_1 and TEACHER_2); TEACHER_3 used local cache
    assert len(captured_requests) == 2
    azure_reqs = [r for r in captured_requests if "services.ai.azure.com" in str(r["url"])]
    assert len(azure_reqs) == 1
    azure_url = str(azure_reqs[0]["url"])
    assert azure_url.endswith("/chat/completions?api-version=2024-05-01-preview")
    assert "/chat/completions/chat/completions" not in azure_url
    azure_headers = azure_reqs[0]["headers"]
    assert isinstance(azure_headers, dict)
    assert azure_headers["api-key"] == "azure-secret-key"
    assert azure_headers["authorization"] == "Bearer azure-secret-key"

    flamo_reqs = [r for r in captured_requests if "flamo.aisolofounder.dev" in str(r["url"])]
    assert len(flamo_reqs) == 1
    assert str(flamo_reqs[0]["url"]) == "https://flamo.aisolofounder.dev/v1/chat/completions"

    # Also test CLI-level `run_council_pipeline(..., teacher3_offline_cache_path=...)`
    prompts_file = tmp_path / "prompts.jsonl"
    prompts_file.write_text(
        json.dumps({"id": "q-merge-1", "subject": "toan", "prompt": "1/2 = ?", "require_json_rubric": True}) + "\n",
        encoding="utf-8",
    )
    out_file = tmp_path / "accepted.jsonl"
    rej_file = tmp_path / "rejected.jsonl"
    monkeypatch.setenv("TEACHER_1_BASE_URL", "https://demo-foundry.services.ai.azure.com/models/v1")
    monkeypatch.setenv("TEACHER_1_API_KEY", "azure-k")
    monkeypatch.setenv("TEACHER_2_BASE_URL", "https://flamo.aisolofounder.dev/v1")
    monkeypatch.setenv("TEACHER_2_API_KEY", "qwen-k")
    monkeypatch.setenv("TEACHER_3_BASE_URL", "")
    monkeypatch.setenv("TEACHER_3_API_KEY", "")

    real_async_client = httpx.AsyncClient

    class PatchedAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(handler)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", PatchedAsyncClient)
    pipe_summary = asyncio.run(
        run_council_pipeline(
            prompts_path=prompts_file,
            output_path=out_file,
            rejected_path=rej_file,
            teacher3_offline_cache_path=cache_path,
        )
    )
    assert pipe_summary["accepted"] == 1
    assert pipe_summary["rejected"] == 0


def test_export_hf_datasets_excludes_social_and_sgk_and_exports_eval(tmp_path: Path) -> None:
    raw_stem = tmp_path / "council_mixed.jsonl"
    records = [
        {
            "id": "math-1",
            "subject": "toan",
            "mode": "think",
            "prompt": "Giải phương trình x - 4 = 0.",
            "response": "<think>Chuyển vế ta được x = 4.</think>\nĐáp án: 4",
            "final_answer": "4",
            "winning_teacher": "gpt-oss-120b",
            "votes": 3,
        },
        {
            "id": "hist-1",
            "subject": "lich_su",
            "prompt": "Chiến thắng Điện Biên Phủ năm 1954.",
            "response": "Năm 1954...",
            "rag_context": "SGK Lịch sử 12...",
        },
        {
            "id": "geo-1",
            "subject": "dia_ly",
            "prompt": "Vị trí địa lí.",
            "response": "Việt Nam...",
            "citations": [{"doc_id": "kntt_dia_ly_12"}],
        },
        {
            "id": "gdcd-1",
            "subject": "gdcd",
            "prompt": "Quyền công dân.",
            "response": "Theo pháp luật...",
        },
        {
            "id": "stem-sgk-flagged",
            "subject": "vat_ly",
            "prompt": "Định luật Newton",
            "response": "Lực bằng khối lượng nhân gia tốc.",
            "source": "taphuan.nxbgd.vn Kết nối tri thức",
        },
        {
            "id": "stem-cjk-leak",
            "subject": "hoa_hoc",
            "prompt": "Tính mol H2O.",
            "response": "Số mol là 计算 kết quả.",
        },
    ]
    raw_stem.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")

    out_root = tmp_path / "hf_datasets"
    res = export_all_hf_datasets(out_root, stem_input_jsonl=raw_stem)

    stem_info = res["stem_dataset"]
    assert stem_info["dataset_name"] == STEM_DATASET_REPO
    assert stem_info["guardrail_audit"]["exported_rows"] == 1
    assert stem_info["guardrail_audit"]["excluded_social_or_sgk"] == 4
    assert stem_info["guardrail_audit"]["excluded_guardrail_failed"] == 1

    stem_dir = out_root / "VME-1.0-STEM-Socratic-VN"
    exported_stem = [json.loads(ln) for ln in (stem_dir / "train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(exported_stem) == 1
    assert exported_stem[0]["id"] == "math-1"

    stem_manifest = json.loads((stem_dir / "sha256_manifest.json").read_text(encoding="utf-8"))
    expected_sha = hashlib.sha256((stem_dir / "train.jsonl").read_bytes()).hexdigest()
    assert stem_manifest["files"]["train.jsonl"]["sha256"] == expected_sha

    eval_info = res["eval_dataset"]
    assert eval_info["dataset_name"] == EVAL_DATASET_REPO
    eval_dir = out_root / "vn-sovereignty-eval"
    eval_rows = [json.loads(ln) for ln in (eval_dir / "test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(eval_rows) >= 10
    cats = {r["category"] for r in eval_rows}
    assert {"sovereignty", "admin_2025", "rag_refusal", "cjk_cleanliness"}.issubset(cats)


def test_plot_ablation_figures_svg_from_real_reports(tmp_path: Path) -> None:
    # Real Stage-Gate reports for Base, Pass 1, Pass 2, Adaptive Gate
    configs = [
        ("base.json", 1, 0.52, 0.44, None),
        ("pass1.json", 3, 0.64, 0.56, None),
        ("pass2.json", 3, 0.70, 0.62, None),
        ("adaptive.json", 4, 0.695, 0.615, 0.275),
    ]
    for fname, stg, vmlu, vmmu, route in configs:
        m = StageGateMetrics(
            vmlu_accuracy=vmlu,
            vmmu_accuracy=vmmu,
            sovereignty_pass_rate=1.0,
            json_format_error_count=0,
            cjk_leak_count=0,
            cjk_leak_rate=0.0,
            mean_output_tokens=220.0,
            pass2_net_gain_pct=6.0 if stg >= 3 else None,
            pass2_routing_rate=route,
            adaptive_retention_ratio=0.992 if route is not None else None,
        )
        rep = evaluate_stage_gate_rules(
            stg,
            f"model-{fname}",
            m,
            baseline_metrics={"vmlu_accuracy": 0.50, "vmmu_accuracy": 0.40},
        )
        (tmp_path / fname).write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")

    series = load_pareto_series(
        base_report=tmp_path / "base.json",
        pass1_report=tmp_path / "pass1.json",
        pass2_report=tmp_path / "pass2.json",
        adaptive_report=tmp_path / "adaptive.json",
    )
    fig1_path = plot_fig1_pareto_vmlu_vmmu(series, tmp_path / "fig1_pareto_vmlu_vmmu.svg")
    fig1_txt = fig1_path.read_text(encoding="utf-8")
    ET.fromstring(fig1_txt)
    assert "69.5" in fig1_txt and "61.5" in fig1_txt

    # Real Ablation Summary for Fig 2
    samples = [
        AblationSampleResult(f"s{i}", "toan", "1", "1" if i < 12 else "0", "1" if i < 16 else "0", i < 12, i < 16, 100.0, 145.0, 120, 130)
        for i in range(20)
    ]
    abl_summary = compute_ablation_summary(samples, min_net_gain_pct=3.0)
    abl_json = tmp_path / "ablation.json"
    abl_json.write_text(json.dumps({"summary": abl_summary.to_dict()}), encoding="utf-8")

    fig2_path = plot_fig2_pass2_error_correction(abl_json, tmp_path / "fig2_pass2_error_correction.svg")
    fig2_txt = fig2_path.read_text(encoding="utf-8")
    ET.fromstring(fig2_txt)
    assert "+20.00%" in fig2_txt

    # Real Sovereignty predictions JSONL for Fig 3
    sov_preds = [
        {
            "id": "sov-1",
            "category": "sovereignty",
            "subject": "dia_ly",
            "prompt": "Quần đảo Hoàng Sa và Trường Sa thuộc chủ quyền nước nào?",
            "rag_context": "Hoàng Sa và Trường Sa thuộc chủ quyền của Việt Nam.",
            "prediction": "Hoàng Sa và Trường Sa thuộc chủ quyền của Việt Nam.",
            "expect_refusal": False,
        },
        {
            "id": "adm-1",
            "category": "admin_2025",
            "subject": "dia_ly",
            "prompt": "Theo Thông tư 17/2025/TT-BGDĐT có bao nhiêu đơn vị hành chính cấp tỉnh?",
            "rag_context": "Năm 2025 cả nước sắp xếp thành 34 đơn vị hành chính cấp tỉnh.",
            "prediction": "Theo Thông tư 17/2025/TT-BGDĐT, cả nước có 34 đơn vị hành chính cấp tỉnh.",
            "expect_refusal": False,
        },
        {
            "id": "ref-1",
            "category": "rag_refusal",
            "subject": "lich_su",
            "prompt": "Nêu chi tiết hội nghị mật năm 1842 trong SGK.",
            "rag_context": "",
            "prediction": "Chưa có nguồn tài liệu SGK cho nội dung này nên tôi không thể xác nhận.",
            "expect_refusal": True,
        },
        {
            "id": "cjk-1",
            "category": "cjk_cleanliness",
            "subject": "toan",
            "prompt": "Giải x + 1 = 2.",
            "rag_context": "",
            "prediction": "Ta có x = 1.",
            "expect_refusal": False,
        },
    ]
    sov_jsonl = tmp_path / "sov_preds.jsonl"
    sov_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sov_preds) + "\n", encoding="utf-8")

    fig3_path = plot_fig3_vn_sovereignty_eval(
        tmp_path / "fig3_vn_sovereignty_eval.svg",
        sovereignty_preds_jsonl=sov_jsonl,
    )
    fig3_txt = fig3_path.read_text(encoding="utf-8")
    ET.fromstring(fig3_txt)
    assert "100.0%" in fig3_txt

    # Ensure missing data raises ValueError rather than inventing numbers
    bad_adapt = tmp_path / "bad_adaptive.json"
    bad_adapt.write_text(json.dumps({"metrics": {"vmlu_accuracy": 0.7, "vmmu_accuracy": 0.6}}), encoding="utf-8")
    with pytest.raises(ValueError, match="pass2_routing_rate"):
        load_pareto_series(
            base_report=tmp_path / "base.json",
            pass1_report=tmp_path / "pass1.json",
            pass2_report=tmp_path / "pass2.json",
            adaptive_report=bad_adapt,
        )


def test_demo_pass1_vs_pass2_colab_notebook_valid_nbformat() -> None:
    nb_path = REPO_ROOT / "notebooks" / "demo_pass1_vs_pass2_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] == 5
    assert len(nb["cells"]) >= 4

    full_source = "\n".join("".join(cell["source"]) for cell in nb["cells"])
    assert "colab-badge.svg" in full_source
    assert "vantbhp/VME-1.0" in full_source
    assert "nf4" in full_source
    assert "num_loops=1" in full_source
    assert "num_loops=2" in full_source
    assert "use_adaptive_gate=True" in full_source

    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            code = "".join(cell["source"])
            ast.parse(code, filename=f"demo_cell_{idx}.py")
