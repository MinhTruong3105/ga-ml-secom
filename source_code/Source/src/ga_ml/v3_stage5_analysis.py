from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon
import numpy as np
import pandas as pd

from .tracking.experiment_logger import ensure_output_dir, write_csv, write_json
from .v3_checkpoint import sha256_json


COLORS={"baseline":"#6B7280","ga_v3":"#2563EB","random_search":"#F97316"}
LABELS={"baseline":"Baseline","ga_v3":"GA V3","random_search":"Random Search"}


def load_analysis_config(path: str | Path) -> dict[str,Any]:
    source=Path(path).resolve(); config=json.loads(source.read_text(encoding="utf-8-sig")); root=source.parent.parent
    for key in ("stage3_directory","stage4_directory","checkpoint_directory","output_directory"):
        value=Path(config[key]); config[key]=str(value if value.is_absolute() else (root/value).resolve())
    config["_config_path"]=str(source); return config


def _save(fig, path: Path):
    path.parent.mkdir(parents=True,exist_ok=True); temp=path.with_suffix(path.suffix+".tmp")
    fig.savefig(temp,dpi=180,bbox_inches="tight",format="png"); plt.close(fig); temp.replace(path)


def _save_diagram(fig, path: Path):
    """Persist report diagrams as both print-friendly PNG and editable SVG."""
    path.parent.mkdir(parents=True,exist_ok=True)
    png_temp=path.with_suffix(path.suffix+".tmp")
    svg_path=path.with_suffix(".svg"); svg_temp=svg_path.with_suffix(".svg.tmp")
    fig.savefig(png_temp,dpi=240,bbox_inches="tight",facecolor="white",format="png")
    fig.savefig(svg_temp,bbox_inches="tight",facecolor="white",format="svg")
    plt.close(fig); png_temp.replace(path); svg_temp.replace(svg_path)


def _diagram_box(ax, center, text, width=1.7, height=.85, face="#E8F0FE", edge="#2563EB", fontsize=10):
    x,y=center
    patch=FancyBboxPatch((x-width/2,y-height/2),width,height,boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.5,edgecolor=edge,facecolor=face,zorder=2)
    ax.add_patch(patch); ax.text(x,y,text,ha="center",va="center",fontsize=fontsize,color="#111827",zorder=3)
    return patch


def _diagram_arrow(ax, start, end, text=None, color="#4B5563", connectionstyle="arc3"):
    arrow=FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=13,linewidth=1.4,color=color,
        connectionstyle=connectionstyle,zorder=1)
    ax.add_patch(arrow)
    if text:
        x=(start[0]+end[0])/2; y=(start[1]+end[1])/2
        ax.text(x,y+.14,text,ha="center",va="bottom",fontsize=8.5,color=color)


def _report_diagrams(figures: Path):
    plt.rcParams["font.family"]="DejaVu Sans"

    # Figure 08: implementation architecture and data flow.  The two-row
    # arrangement keeps labels readable when the figure is placed on an A4 page.
    fig,ax=plt.subplots(figsize=(8.2,7.2)); ax.set_xlim(0,8.2); ax.set_ylim(0,7.2); ax.axis("off")
    ax.set_title("Kiến trúc tổng thể hệ thống GA-ML",fontsize=15,fontweight="bold",pad=14)
    nodes=[
        ((1.35,5.55),"Cấu hình\nJSON",1.7,"#F3F4F6","#6B7280"),
        ((4.10,5.55),"Nạp dữ liệu và\nquản lý phân chia",2.25,"#EEF2FF","#4F46E5"),
        ((6.85,5.55),"Tiền xử lý\ntrong từng fold",2.05,"#ECFDF5","#059669"),
        ((6.85,3.55),"Đánh giá fitness\nCV trong + F2",2.05,"#E8F0FE","#2563EB"),
        ((4.10,3.55),"GA / Random Search\n80 ứng viên duy nhất",2.25,"#FFF7ED","#F97316"),
        ((1.35,3.55),"Đánh giá fold ngoài\nvà lưu dự đoán",2.05,"#F5F3FF","#7C3AED"),
    ]
    for center,text_,width,face,edge in nodes: _diagram_box(ax,center,text_,width=width,face=face,edge=edge)
    _diagram_arrow(ax,(2.25,5.55),(2.91,5.55)); _diagram_arrow(ax,(5.27,5.55),(5.78,5.55))
    _diagram_arrow(ax,(6.85,5.08),(6.85,4.03)); _diagram_arrow(ax,(5.72,3.55),(5.28,3.55))
    _diagram_arrow(ax,(2.93,3.55),(2.42,3.55))
    _diagram_box(ax,(5.15,1.65),"Checkpoint + trạng thái RNG + checksum\nCache tiền xử lý và dự đoán",width=4.55,height=1.0,face="#F9FAFB",edge="#6B7280")
    _diagram_arrow(ax,(4.55,3.08),(4.80,2.18))
    _diagram_arrow(ax,(5.55,2.18),(5.05,3.08))
    ax.text(6.12,2.60,"Lưu, tiếp tục và tái sử dụng cache",ha="center",va="center",fontsize=8.2,
        color="#4B5563",bbox={"facecolor":"white","edgecolor":"none","pad":1.5},zorder=4)
    _diagram_box(ax,(1.35,1.65),"CSV, báo cáo\n7 biểu đồ + 3 sơ đồ",width=2.05,height=1.0,face="#ECFDF5",edge="#059669")
    _diagram_arrow(ax,(1.35,3.08),(1.35,2.18))
    ax.text(4.1,.45,"Tập kiểm tra ngoài chỉ dùng để đánh giá một lần; không tham gia fitness hay chọn ngưỡng.",
        ha="center",va="center",fontsize=10,color="#374151",fontstyle="italic")
    _save_diagram(fig,figures/"08_system_architecture.png")

    # Figure 09: exact GA control flow used by the final protocol.
    fig,ax=plt.subplots(figsize=(9.2,10.2)); ax.set_xlim(0,9.2); ax.set_ylim(0,10.2); ax.axis("off")
    ax.set_title("Lưu đồ thuật toán di truyền trong giao thức cuối",fontsize=15,fontweight="bold",pad=12)
    _diagram_box(ax,(4.6,9.25),"Khởi tạo population\n8 chromosome",width=2.8,face="#EEF2FF",edge="#4F46E5")
    _diagram_box(ax,(4.6,7.85),"Đánh giá fitness\n3 fold trong + ngưỡng OOF",width=3.5,height=1.0,face="#E8F0FE",edge="#2563EB")
    _diagram_box(ax,(4.6,6.35),"Ghi checkpoint\nCập nhật nghiệm tốt nhất",width=3.15,face="#F9FAFB",edge="#6B7280")
    diamond=np.array([[4.6,5.35],[6.15,4.65],[4.6,3.95],[3.05,4.65]])
    ax.add_patch(Polygon(diamond,closed=True,facecolor="#FFF7ED",edgecolor="#F97316",linewidth=1.6,zorder=2))
    ax.text(4.6,4.65,"Đủ 80 ứng viên\nduy nhất?",ha="center",va="center",fontsize=10,zorder=3)
    _diagram_box(ax,(4.6,2.95),"Chọn lọc tournament k = 2",width=3.05,face="#ECFDF5",edge="#059669")
    _diagram_box(ax,(4.6,1.65),"Uniform / arithmetic crossover\nMutation + kiểm soát trùng",width=3.85,height=.95,face="#ECFDF5",edge="#059669")
    _diagram_box(ax,(7.65,4.65),"Trả về chromosome tốt nhất\nvà ngưỡng đã chọn",width=2.7,height=1.0,face="#F5F3FF",edge="#7C3AED")
    _diagram_arrow(ax,(4.6,8.78),(4.6,8.38)); _diagram_arrow(ax,(4.6,7.32),(4.6,6.82)); _diagram_arrow(ax,(4.6,5.9),(4.6,5.38))
    _diagram_arrow(ax,(4.6,3.95),(4.6,3.4),"Không"); _diagram_arrow(ax,(6.15,4.65),(6.28,4.65),"Có")
    _diagram_arrow(ax,(4.6,2.5),(4.6,2.13))
    _diagram_arrow(ax,(2.62,1.65),(2.83,7.85),"Thế hệ mới",connectionstyle="arc3,rad=-0.30")
    ax.text(4.6,.65,"Giữ lại 1 cá thể tốt nhất • Tắt dừng sớm • Ứng viên trùng không tính vào ngân sách",
        ha="center",va="center",fontsize=9.5,color="#374151",fontstyle="italic")
    _save_diagram(fig,figures/"09_ga_flowchart.png")

    # Figure 10: development-to-final experimental protocol in two rows so the
    # text remains legible at report width.
    fig,ax=plt.subplots(figsize=(8.2,7.1)); ax.set_xlim(0,8.2); ax.set_ylim(0,7.1); ax.axis("off")
    ax.set_title("Giao thức thực nghiệm từ phát triển đến xác nhận cuối",fontsize=15,fontweight="bold",pad=14)
    stages=[
        ((1.35,5.45),"Giai đoạn 1\nBaseline và\nhạ tầng sạch",2.05,"#F3F4F6","#6B7280"),
        ((4.10,5.45),"Giai đoạn 2\nChọn cơ chế GA\n12 → 6 → 3",2.25,"#EEF2FF","#4F46E5"),
        ((6.85,5.45),"Giai đoạn 3\nSo sánh ngân sách\n20 → 40 → 80",2.15,"#FFF7ED","#F97316"),
        ((6.85,3.45),"Đóng băng cơ chế, ngân sách,\ncấu hình và mã băm",2.70,"#FEF2F2","#DC2626"),
        ((4.10,3.45),"Giai đoạn 4\nNested CV 5×3\nGA và Random Search",2.25,"#E8F0FE","#2563EB"),
        ((1.35,3.45),"Giai đoạn 5\nPhân tích hậu nghiệm\nkhông fit mới",2.15,"#ECFDF5","#059669"),
    ]
    for center,text_,width,face,edge in stages: _diagram_box(ax,center,text_,width=width,height=1.25,face=face,edge=edge,fontsize=9.5 if "Đóng băng" in text_ else 10)
    _diagram_arrow(ax,(2.42,5.45),(2.93,5.45)); _diagram_arrow(ax,(5.27,5.45),(5.73,5.45))
    _diagram_arrow(ax,(6.85,4.80),(6.85,4.10)); _diagram_arrow(ax,(5.65,3.45),(5.25,3.45))
    _diagram_arrow(ax,(2.95,3.45),(2.45,3.45))
    ax.plot([5.52,5.52],[2.65,4.25],color="#DC2626",linewidth=1.2,linestyle="--",alpha=.75)
    ax.text(5.52,4.36,"Ranh giới trước xác nhận cuối",ha="center",va="bottom",fontsize=9,color="#B91C1C")
    _diagram_box(ax,(2.65,1.65),"Bằng chứng cuối\nkhông dùng để điều chỉnh ngược",width=3.25,height=.85,face="#EFF6FF",edge="#2563EB",fontsize=9.2)
    _diagram_box(ax,(6.35,1.65),"Bằng chứng phát triển\ncho phép điều chỉnh giao thức",width=2.85,height=.85,face="#F9FAFB",edge="#6B7280",fontsize=9.2)
    ax.text(4.1,.45,"Kết quả cuối là nested CV trên cùng dữ liệu, không phải kiểm định ngoài hay tuyên bố triển khai.",
        ha="center",va="center",fontsize=10,color="#374151",fontstyle="italic")
    _save_diagram(fig,figures/"10_experimental_protocol.png")


def _states(root: Path) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    selected=[]; evaluations=[]; generations=[]
    for path in sorted(root.rglob("state.json")):
        envelope=json.loads(path.read_text(encoding="utf-8")); payload=envelope["payload"]
        if envelope.get("checksum")!=sha256_json(payload): raise RuntimeError(f"Checkpoint checksum mismatch: {path}")
        identity=payload["identity"]; method=identity["method"]; fold=int(identity["outer_fold"])
        best=payload.get("global_best_record") or {}
        selected.append({"method":method,"outer_fold":fold,"checkpoint_status":payload.get("status"),"checksum_valid":True,
            **{key:best.get(key) for key in ["chromosome_id","fitness","decision_threshold","missing_threshold","use_missing_indicator","scaler","correlation_threshold","log10_C","C","class_weight_fail","mean_feature_count"]}})
        rows=pd.DataFrame(payload.get("evaluation_rows",[]))
        if len(rows):
            rows=rows.reset_index(drop=True)
            rows["attempt_number"]=np.arange(1,len(rows)+1)
            cache_hit=rows.get("cache_hit",pd.Series(False,index=rows.index)).fillna(False).astype(bool)
            rows["candidate_number"]=(~cache_hit).cumsum().where(~cache_hit)
            rows["cumulative_best_fitness"]=pd.to_numeric(rows.fitness).where(~cache_hit).cummax()
            rows["method"]=method; rows["outer_fold"]=fold; evaluations.append(rows)
        grows=pd.DataFrame(payload.get("generation_rows",[]))
        if len(grows): grows["method"]=method; grows["outer_fold"]=fold; generations.append(grows)
    return pd.DataFrame(selected),pd.concat(evaluations,ignore_index=True),pd.concat(generations,ignore_index=True) if generations else pd.DataFrame()


def _budget_tables(stage3: Path) -> tuple[pd.DataFrame,pd.DataFrame]:
    summary=pd.read_csv(stage3/"budget_summary.csv"); paired=pd.read_csv(stage3/"paired_differences.csv")
    ga=summary[summary.method.eq("ga_v3")].sort_values("candidate_budget").copy(); best=float(ga.mean_f2.max())
    ga["f2_retention_vs_best"]=ga.mean_f2/best; ga["fits_per_context"]=ga.cumulative_model_fits/ga.contexts
    return summary,paired


def _error_overlap(predictions: pd.DataFrame, outer: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame]:
    thresholds=outer.set_index(["outer_fold","method"]).decision_threshold.to_dict(); frame=predictions.copy()
    frame["threshold"]=[thresholds[(int(f),m)] for f,m in zip(frame.outer_fold,frame.method)]
    frame["predicted"]=(frame.probability>=frame.threshold).astype(int); frame["correct"]=frame.predicted.eq(frame.y_true)
    pivot=frame.pivot(index=["outer_fold","sample_position","y_true"],columns="method",values="correct").reset_index()
    ga=pivot.ga_v3.astype(bool); rs=pivot.random_search.astype(bool)
    pivot["ga_vs_random_category"]=np.select([ga&rs,ga&~rs,~ga&rs],["both_correct","ga_only_correct","random_only_correct"],default="both_wrong")
    overlap=pivot.groupby("ga_vs_random_category",as_index=False).size().rename(columns={"size":"samples"})
    order=["both_correct","ga_only_correct","random_only_correct","both_wrong"]
    overlap["ga_vs_random_category"]=pd.Categorical(overlap.ga_vs_random_category,order,ordered=True); overlap=overlap.sort_values("ga_vs_random_category")
    confusion=frame.groupby(["outer_fold","method"]).apply(lambda g: pd.Series({"tn":int(((g.y_true==0)&(g.predicted==0)).sum()),"fp":int(((g.y_true==0)&(g.predicted==1)).sum()),"fn":int(((g.y_true==1)&(g.predicted==0)).sum()),"tp":int(((g.y_true==1)&(g.predicted==1)).sum())}),include_groups=False).reset_index()
    return overlap,confusion


def _plots(output: Path, budget: pd.DataFrame, outer: pd.DataFrame, stats: pd.DataFrame, evaluations: pd.DataFrame, overlap: pd.DataFrame):
    plt.style.use("seaborn-v0_8-whitegrid"); figures=output/"figures"
    fig,ax=plt.subplots(figsize=(7.2,4.5))
    for method in ["ga_v3","random_search"]:
        g=budget[budget.method.eq(method)].sort_values("candidate_budget"); ax.errorbar(g.candidate_budget,g.mean_f2,yerr=g.f2_std,marker="o",capsize=4,lw=2,color=COLORS[method],label=LABELS[method])
    ax.set(xlabel="Ngân sách ứng viên",ylabel="F2 trung bình trên fold ngoài",title="Hiệu quả theo ngân sách tìm kiếm"); ax.set_xticks(sorted(budget.candidate_budget.unique())); ax.legend(); _save(fig,figures/"01_budget_performance.png")

    metrics=["f2","pr_auc","recall","precision"]
    metric_titles={"f2":"F2","pr_auc":"PR-AUC","recall":"Độ nhạy","precision":"Độ chính xác"}
    fig,axes=plt.subplots(1,4,figsize=(13,3.8),sharex=False)
    for ax,metric in zip(axes,metrics):
        g=stats[stats.metric.eq(metric)].set_index("method").loc[["baseline","ga_v3","random_search"]]
        yerr=np.vstack([g["mean"]-g.ci_low,g.ci_high-g["mean"]]); ax.bar(range(3),g["mean"],yerr=yerr,capsize=3,color=[COLORS[x] for x in g.index]); ax.set_xticks(range(3),[LABELS[x] for x in g.index],rotation=35,ha="right"); ax.set_title(metric_titles[metric]); ax.set_ylim(bottom=0)
    fig.suptitle("So sánh các chỉ số trên kiểm định chéo lồng 5 fold"); _save(fig,figures/"02_final_metric_comparison.png")

    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for method in ["baseline","ga_v3","random_search"]:
        g=outer[outer.method.eq(method)].sort_values("outer_fold"); ax.plot(g.outer_fold,g.f2,marker="o",lw=2,color=COLORS[method],label=LABELS[method])
    ax.set(xlabel="Fold ngoài",ylabel="F2",title="Độ ổn định F2 theo fold ngoài"); ax.set_xticks(sorted(outer.outer_fold.unique())); ax.legend(); _save(fig,figures/"03_fold_stability.png")

    fig,ax=plt.subplots(figsize=(7,4.8))
    for method in ["baseline","ga_v3","random_search"]:
        g=outer[outer.method.eq(method)]; ax.scatter(g.fp,g.fn,s=35,alpha=.45,color=COLORS[method]); ax.scatter(g.fp.mean(),g.fn.mean(),s=150,marker="X",color=COLORS[method],label=f"{LABELS[method]} trung bình")
    ax.set(xlabel="Dương tính giả (FP)",ylabel="Âm tính giả (FN)",title="Đánh đổi FP/FN theo fold ngoài"); ax.legend(); _save(fig,figures/"04_fp_fn_tradeoff.png")

    fig,axes=plt.subplots(1,2,figsize=(12,4.2),sharey=True)
    for ax,method in zip(axes,["ga_v3","random_search"]):
        g=evaluations[evaluations.method.eq(method) & evaluations.candidate_number.notna()]
        for _,fold in g.groupby("outer_fold"): ax.plot(fold.candidate_number,fold.cumulative_best_fitness,color=COLORS[method],alpha=.22,lw=1)
        median=g.pivot(index="candidate_number",columns="outer_fold",values="cumulative_best_fitness").median(axis=1); ax.plot(median.index,median.values,color=COLORS[method],lw=3,label="Trung vị 5 fold"); ax.set(title=LABELS[method],xlabel="Ứng viên duy nhất đã đánh giá"); ax.set_xlim(1,80); ax.legend()
    axes[0].set_ylabel("Fitness trong tốt nhất tích lũy"); fig.suptitle("Quá trình hội tụ của tìm kiếm"); _save(fig,figures/"05_search_convergence.png")

    search=outer[outer.method.isin(["ga_v3","random_search"])]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2))
    for method in ["ga_v3","random_search"]:
        g=search[search.method.eq(method)].sort_values("outer_fold"); axes[0].plot(g.outer_fold,g.decision_threshold,marker="o",lw=2,color=COLORS[method],label=LABELS[method]); axes[1].plot(g.outer_fold,g.n_features_to_model,marker="o",lw=2,color=COLORS[method],label=LABELS[method])
    fold_ticks=sorted(search.outer_fold.unique())
    axes[0].set(xlabel="Fold ngoài",ylabel="Ngưỡng",title="Ngưỡng chọn từ OOF trong"); axes[1].set(xlabel="Fold ngoài",ylabel="Số đặc trưng",title="Số đặc trưng của nghiệm được chọn")
    axes[0].set_xticks(fold_ticks); axes[1].set_xticks(fold_ticks); axes[0].legend(); axes[1].legend(); _save(fig,figures/"06_thresholds_features.png")

    fig,ax=plt.subplots(figsize=(7,4.2)); labels={"both_correct":"Cả hai đúng","ga_only_correct":"Chỉ GA đúng","random_only_correct":"Chỉ RS đúng","both_wrong":"Cả hai sai"}
    ax.bar([labels[str(x)] for x in overlap.ga_vs_random_category],overlap.samples,color=["#4CAF50",COLORS["ga_v3"],COLORS["random_search"],"#9CA3AF"]); ax.set(ylabel="Số mẫu",title="Mức chồng lấp lỗi GA và Random Search"); ax.tick_params(axis="x",rotation=20); _save(fig,figures/"07_error_overlap.png")
    _report_diagrams(figures)


def run_stage5_analysis(config: dict[str,Any]) -> dict[str,Any]:
    output=ensure_output_dir(config["output_directory"]); stage3=Path(config["stage3_directory"]); stage4=Path(config["stage4_directory"]); checkpoints=Path(config["checkpoint_directory"])
    decision=json.loads((stage4/"decision.json").read_text(encoding="utf-8"))
    if not decision.get("stage4_pass"): raise RuntimeError("Stage 5 requires a passing Stage 4 decision")
    budget,paired_budget=_budget_tables(stage3); outer=pd.read_csv(stage4/"outer_results.csv"); stats=pd.read_csv(stage4/"statistical_summary.csv"); predictions=pd.read_csv(stage4/"outer_predictions.csv")
    selected,evaluations,generations=_states(checkpoints); overlap,confusion=_error_overlap(predictions,outer)
    if not (len(selected)==10 and selected.checksum_valid.all() and selected.checkpoint_status.eq("completed").all()): raise RuntimeError("Stage 5 checkpoint validation failed")
    if int(confusion[["tn","fp","fn","tp"]].to_numpy().sum())!=len(predictions): raise RuntimeError("Prediction accounting mismatch")
    budget_efficiency=budget.copy(); budget_efficiency["fits_per_context"]=budget_efficiency.cumulative_model_fits/budget_efficiency.contexts
    fold_stability=outer[["outer_fold","method","f2","pr_auc","recall","precision","fp","fn","decision_threshold","n_features_to_model"]].copy()
    write_csv(budget_efficiency,output/"budget_efficiency.csv"); write_csv(fold_stability,output/"fold_stability.csv"); write_csv(selected.sort_values(["method","outer_fold"]),output/"selected_chromosomes.csv")
    write_csv(evaluations,output/"search_trajectory.csv"); write_csv(generations,output/"generation_diagnostics.csv"); write_csv(overlap,output/"error_overlap.csv"); write_csv(confusion,output/"prediction_confusion_validation.csv")
    _plots(output,budget,outer,stats,evaluations,overlap)
    summary=outer.groupby("method",as_index=False).agg(mean_f2=("f2","mean"),f2_std=("f2","std"),mean_pr_auc=("pr_auc","mean"),mean_recall=("recall","mean"),mean_precision=("precision","mean"),mean_fp=("fp","mean"),mean_fn=("fn","mean"))
    write_csv(summary,output/"executive_summary.csv")
    ga=summary[summary.method.eq("ga_v3")].iloc[0]; rs=summary[summary.method.eq("random_search")].iloc[0]; base=summary[summary.method.eq("baseline")].iloc[0]
    pair=pd.read_csv(stage4/"paired_comparisons.csv"); gp=pair[pair.method.eq("ga_v3")].iloc[0]; ov=overlap.set_index("ga_vs_random_category").samples
    report=["# Giai đoạn 5 — Phân tích kết quả và trực quan hóa","","## Kết luận điều hành","",
        f"GA V3 là phương pháp đứng đầu theo luật đã đóng băng: F2={ga.mean_f2:.4f}, so với Random Search={rs.mean_f2:.4f} và baseline={base.mean_f2:.4f}.",
        f"GA thắng {int(gp.wins)}/{int(gp.pairs)} outer fold; chênh lệch F2 trung bình {gp.mean_difference:+.4f}, bootstrap CI [{gp.ci_low:+.4f}, {gp.ci_high:+.4f}] vẫn chứa 0.","",
        "## Hiệu quả ngân sách","",
        "Budget 40 được giữ cho phát triển vì đạt 96,4% F2 của budget 80 với một nửa logical fits. Budget 80 chỉ dùng cho xác nhận cuối; không có cơ sở để tiếp tục tăng ngân sách trên cùng dữ liệu.","",
        "## Trade-off vận hành","",
        f"So với Random Search, GA tăng recall từ {rs.mean_recall:.4f} lên {ga.mean_recall:.4f}, giảm FN từ {rs.mean_fn:.1f} xuống {ga.mean_fn:.1f}, trong khi FP gần tương đương ({ga.mean_fp:.1f} so với {rs.mean_fp:.1f}).",
        f"So với baseline, GA giảm FN từ {base.mean_fn:.1f} xuống {ga.mean_fn:.1f} nhưng tăng FP từ {base.mean_fp:.1f} lên {ga.mean_fp:.1f}; đây là đánh đổi chính cần trình bày trong bảo vệ.","",
        "## Chồng lấp lỗi GA–Random Search","",
        f"Cả hai đúng: {int(ov.get('both_correct',0))} mẫu; chỉ GA đúng: {int(ov.get('ga_only_correct',0))}; chỉ Random Search đúng: {int(ov.get('random_only_correct',0))}; cả hai sai: {int(ov.get('both_wrong',0))}.","",
        "## Độ ổn định và giới hạn","",
        f"Độ lệch chuẩn F2 của GA là {ga.f2_std:.4f}, Random Search là {rs.f2_std:.4f}. Chỉ có 5 outer fold và CI chênh lệch chứa 0, vì vậy kết quả là bằng chứng cấp đồ án chứ không phải khẳng định ưu thế phổ quát.",
        "Outer predictions đã được dùng chỉ để phân tích sau khi protocol đóng băng; Giai đoạn 5 không fit hoặc điều chỉnh bất kỳ mô hình nào.","",
        "## Hình sử dụng trong báo cáo","",
        "1. `figures/01_budget_performance.png` — chọn ngân sách.","2. `figures/02_final_metric_comparison.png` — so sánh metric cuối.","3. `figures/03_fold_stability.png` — độ ổn định theo fold.","4. `figures/04_fp_fn_tradeoff.png` — trade-off FP/FN.","5. `figures/05_search_convergence.png` — hội tụ GA/Random Search.","6. `figures/06_thresholds_features.png` — threshold và feature.","7. `figures/07_error_overlap.png` — lỗi chồng lấp.","8. `figures/08_system_architecture.png` — kiến trúc hệ thống.","9. `figures/09_ga_flowchart.png` — lưu đồ GA.","10. `figures/10_experimental_protocol.png` — giao thức thực nghiệm.",""]
    (output/"STAGE5_ANALYSIS_REPORT.md").write_text("\n".join(report),encoding="utf-8")
    quality={"state":"completed","stage5_pass":True,"new_model_fits":0,"source_stage4_pass":True,"checkpoint_states_valid":10,"figures":10,"diagram_svg_files":3,"outer_predictions_analyzed":len(predictions),"threshold_curve_rows_available":int(len(pd.read_csv(stage4/"threshold_curves.csv"))),"claim_scope":"post_hoc_analysis_only_no_model_selection"}
    write_json(quality,output/"analysis_manifest.json"); write_json({key:value for key,value in config.items() if not key.startswith("_")},output/"analysis_config.json"); return quality
