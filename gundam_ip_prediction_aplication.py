#[가상 환경 실행 방법]: python -m venv rick_dias
#(powerShell)[가상 환경 활성화]: .\rick_dias\Scripts\Activate.ps1
#(cmd)[가상 환경 활성화]: .\rick_dias\Scripts\activate.bat
#[어플리메이션 실행시]: [가상환경 활성화 후] -> python gundam_ip_prediction_aplication.py    
#[파워셀에서 코드 실행후, 생성된 URL을 브라우저에서 열어 사용]]
from pathlib import Path
import gradio as gr

from ML_model.ML_model_Loader import load_and_inspect_model, predict_single_feature
from chart_and_LLM_XAI import (
    SLOT_CONFIG,
    explain_xai_concise,
    plot_half_year_histogram,
    plot_ten_year_point_plot,
)


def get_ml_model_dir() -> Path:
    root = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    return root / "ML_model"


def load_all_models(model_dir: Path) -> dict[str, tuple[object, str]]:
    models: dict[str, tuple[object, str]] = {}
    if not model_dir.exists():
        return models
    for p in sorted(model_dir.glob("*.joblib")):
        model, feat = load_and_inspect_model(str(p))
        models[p.name] = (model, str(feat))
    return models


def run_unified_dashboard(
    slot_name: str,
    model_filename: str,
    target_year: int,
    base_input_x: float,
    step_delta_x: float,
    compare_input_x: float,
    question: str,
    model_map: dict[str, tuple[object, str]],
):
    if not model_filename or model_filename not in model_map:
        return "`.joblib` 모델을 찾을 수 없습니다.", None, "모델 경로를 확인해 주세요."

    model, feat = model_map[model_filename]
    cfg = SLOT_CONFIG[slot_name]
    yr = int(target_year)
    unit = "십억 엔"

    coef = float(model.coef_[0]) if hasattr(model, "coef_") else 0.0
    intercept = float(model.intercept_) if hasattr(model, "intercept_") else 0.0

    if cfg["mode"] == "point_10y":
        # target_year - 5 ~ target_year + 5 (총 11개 연도, 10년 폭)
        years = list(range(yr - 5, yr + 6))
        x_vals = [float(base_input_x) + i * float(step_delta_x) for i in range(len(years))]
        pred_df = predict_single_feature(model, feat, x_vals)
        y_vals = [float(v) for v in pred_df["predicted_value"]]

        target_idx = years.index(yr)
        target_pred = y_vals[target_idx]
        prev_pred = y_vals[target_idx - 1] if target_idx > 0 else target_pred
        diff = target_pred - prev_pred
        diff_pct = (diff / prev_pred * 100.0) if prev_pred != 0 else 0.0
        sign = "+" if diff >= 0 else ""

        fig = plot_ten_year_point_plot(
            years=years,
            values_yen=y_vals,
            target_year=yr,
            slot_label=slot_name,
            unit_label=unit,
        )

        summary_md = (
            f"### [{slot_name}] {yr}년 예상 매출: **¥{target_pred:,.4f} {unit}**\n"
            f"- **시계열 범위:** `{years[0]}년 ~ {years[-1]}년` (포인트 플롯, 모델: `{model_filename}` / 피처: `{feat}`)\n"
            f"- **전년({yr - 1}년) 대비 변동:** `{sign}{diff:,.4f} {unit}` (`{sign}{diff_pct:.2f}%`)"
        )

        xai_payload = {
            "slot": slot_name,
            "chart": "point_plot_10y",
            "year": yr,
            "range": f"{years[0]}-{years[-1]}",
            "feature": feat,
            "target_x": round(x_vals[target_idx], 4),
            "target_pred_yen": round(target_pred, 4),
            "prev_year_yen": round(prev_pred, 4),
            "diff_yen": round(diff, 4),
            "diff_pct": round(diff_pct, 2),
            "coef": round(coef, 4),
            "intercept": round(intercept, 4),
        }

    else:
        # 반기별 예측 -> 히스토그램 비교
        target_pred = float(predict_single_feature(model, feat, [float(base_input_x)])["predicted_value"].iloc[0])
        compare_val = float(predict_single_feature(model, feat, [float(compare_input_x)])["predicted_value"].iloc[0])

        if cfg["period"] == "1st_half":
            target_label = f"{yr}년 상반기"
            base_label = f"{yr - 1}년 하반기"
        else:
            target_label = f"{yr}년 하반기"
            base_label = f"{yr}년 상반기"

        diff = target_pred - compare_val
        diff_pct = (diff / compare_val * 100.0) if compare_val != 0 else 0.0
        sign = "+" if diff >= 0 else ""

        fig = plot_half_year_histogram(
            base_label=base_label,
            base_value_yen=compare_val,
            target_label=target_label,
            target_value_yen=target_pred,
            slot_label=slot_name,
            unit_label=unit,
        )

        summary_md = (
            f"### [{slot_name}] {target_label} 예상 매출: **¥{target_pred:,.4f} {unit}**\n"
            f"- **비교 기준({base_label}):** `¥{compare_val:,.4f} {unit}` (모델: `{model_filename}` / 피처: `{feat}`)\n"
            f"- **비교 구간 대비 변동:** `{sign}{diff:,.4f} {unit}` (`{sign}{diff_pct:.2f}%`)"
        )

        xai_payload = {
            "slot": slot_name,
            "chart": "histogram_half_year",
            "target_period": target_label,
            "target_pred_yen": round(target_pred, 4),
            "compare_period": base_label,
            "compare_yen": round(compare_val, 4),
            "diff_yen": round(diff, 4),
            "diff_pct": round(diff_pct, 2),
            "feature": feat,
            "target_x": round(float(base_input_x), 4),
            "compare_x": round(float(compare_input_x), 4),
            "coef": round(coef, 4),
            "intercept": round(intercept, 4),
        }

    try:
        xai_text = explain_xai_concise(xai_payload, question)
    except Exception as e:
        xai_text = f"[XAI 요약] {xai_payload} (LLM 호출 오류: {e})"

    return summary_md, fig, xai_text


def create_app(model_map: dict[str, tuple[object, str]]) -> gr.Blocks:
    default_model = next(iter(model_map.keys()), None)

    with gr.Blocks(title="건담 IP 매출 예측 대시보드") as demo:
        gr.Markdown("## 건담 IP 매출 예측 · 차트 통일 시각화 · XAI 설명")

        with gr.Row():
            slot_dd = gr.Dropdown(
                choices=list(SLOT_CONFIG.keys()),
                value="전체 년도 게임 부문 건담 IP 매출액 예측 모델",
                label="예측 슬롯 선택",
            )
            model_dd = gr.Dropdown(
                choices=list(model_map.keys()),
                value=default_model,
                label="ML_model(.joblib) 선택",
            )
            year_in = gr.Number(value=2027, precision=0, label="조회 연도")

        with gr.Row():
            base_x = gr.Number(value=100.0, label="기준 입력값(X) [연간 시계열 시작 기준 또는 당해 반기]")
            step_x = gr.Number(value=5.0, label="연간 시계열 연차별 입력 증분(포인트 플롯용)")
            comp_x = gr.Number(value=85.0, label="비교 구간 입력값(X) [히스토그램 비교 반기용]")

        q_box = gr.Textbox(
            value="왜 해당 연도/반기 매출액이 이렇게 예측되었는지 근거와 비교 구간 대비 변동을 알려줘.",
            label="XAI 질문 프롬프트",
        )
        run_btn = gr.Button("예측 및 차트 생성", variant="primary")

        summary_out = gr.Markdown()
        with gr.Row():
            chart_out = gr.Plot(label="통일 시각화 차트")
            xai_out = gr.Textbox(label="LangChain XAI 설명", lines=8)

        run_btn.click(
            fn=lambda s, m, y, bx, sx, cx, q: run_unified_dashboard(s, m, y, bx, sx, cx, q, model_map),
            inputs=[slot_dd, model_dd, year_in, base_x, step_x, comp_x, q_box],
            outputs=[summary_out, chart_out, xai_out],
        )

    return demo


def main():
    model_dir = get_ml_model_dir()
    model_map = load_all_models(model_dir)
    demo = create_app(model_map)
    demo.launch()


if __name__ == "__main__":
    main()