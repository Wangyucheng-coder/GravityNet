"""Render the tables used by canonical-gowdy.tex from verified JSON."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VER = ROOT / "verification"

def read(name):
    return json.loads((VER / name).read_bytes())

def number(v):
    if isinstance(v, str):
        return v
    if v == 0:
        return "$0$"
    if 0.01 <= abs(v) < 100:
        return f"${v:.5g}$"
    mantissa, power = f"{v:.3e}".split("e")
    return rf"${mantissa}\times 10^{{{int(power)}}}$"

def table(name, columns, header, rows, summary=None):
    end_row = " " + chr(92) * 2
    lines = [r"\begin{center}\small", rf"\begin{{tabular}}{{{columns}}}", r"\toprule",
             " & ".join(header) + end_row, r"\midrule"]
    lines.extend(" & ".join(map(number, row)) + end_row for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{center}"])
    if summary:
        lines.append(r"{\small " + summary + r"}\par")
    (ROOT / (name + ".tex")).write_bytes(("\n".join(lines) + "\n").encode("utf-8"))

def main():
    a = read("canonical_gowdy.replay.json")
    table("classical-table", "r rrrr", [r"$K$", r"误差 $P$", r"误差 $Q$", r"误差 $\lambda$", r"$\|\beta\|_\infty$"],
          [(str(x["K"]), x["P_error"], x["Q_error"], x["lambda_error"], x["max_correction"]) for x in a["values"]])
    table("classical-controls", "r rr", [r"$K$", r"裸回路差", r"修正回路差"],
          [(str(x["K"]), x["path_rectangle"]["bare"], x["path_rectangle"]["corrected"]) for x in a["values"] if "path_rectangle" in x],
          rf"非零总动量时，一圈积分从 {number(a['nonzero_momentum_control']['loop_integral_initial'])} 到 {number(a['nonzero_momentum_control']['loop_integral_final'])}。"
          rf"最后一档静初值反例的 $\beta(0)/\epsilon^3$ 为 {number(a['negative_flux_control']['rows'][-1]['B_over_epsilon_cubed'])}，解析极限为 {number(a['negative_flux_control']['expected_limit'])}。")
    q = read("translation_quantum.replay.json")
    table("quantum-table", "l r", ["矩阵或积分检查", "报告值"],
          [("降阶求积的最大变化", q["quadrature_change"]), ("直接求积与酉旋转之差", q["rotated_vs_direct_at_z_0_37"]),
           ("原始同荷块留下的对易误差", q["unreplaced_zero_block_commutator_at_start"]), ("统一零频块后的平移守恒误差", q["hamiltonian_J_commutator_max"]),
           ("海森堡平衡残差", q["heisenberg_balance_max"]), ("末态酉性误差", q["unitarity_error_terminal"]),
           ("裸矩阵回路差", q["raw_path_matrix_max"]), ("修正矩阵回路差", q["corrected_path_matrix_max"]),
           ("原始光锥量的最低本征值", q["raw_null_min_eigenvalue"]),
           ("未补钟时修正光锥的最低本征值", q["corrected_null_min_eigenvalue"]),
           (r"全时段正增量的充分阈值 $p_\phi/L$", q["clock_threshold_p_over_L"])])
    b = read("polynomial_adm.json")
    cases = b["tests"]
    methods = [("有限模板", "finite"), ("FFT 对照", "spectral"), ("近邻模板", "nearest"),
               ("投影变分导数", "project_gradients_back_to_B1"), ("改变一支物质梯度", "wrong_matter")]
    def maxabs(kind, bracket):
        return max(abs(x[kind]["residual"][bracket]) for x in cases)
    table("adm-check-table", "l rrr", ["三组检查的最大绝对误差", r"$CC$", r"$DC$", r"$DD$"],
          [(n, maxabs(k, "CC"), maxabs(k, "DC") if k != "wrong_matter" else "—", maxabs(k, "DD") if k != "wrong_matter" else "—") for n, k in methods],
          r"每轴 $B=1$，$S=23,27$，模板半径 10。两个种子中有一个在两种网格上复用。末行仅比较正规括号。所有括号用归一化周期积分。")
    m = read("matching_clocks.json")
    x, y = m["matching_loops"], m["rate_visibility"]
    table("matching-clock-table", "l r", ["检查", "报告值"],
          [("匹配时离开暗态子空间", x["dark_subspace_leakage_norm"]), ("只失谐后的生成元泄漏", x["detuned_material_offblock_norm"]),
           ("只改一环后的生成元泄漏", x["mismatched_flip_offblock_norm"]), ("最低暗态高于全系统基态的能量", x["lowest_dark_minus_full_ground"]),
           ("条件态投影的最大误差", x["relative_system_projector_max_error"]), ("几何初态有倍率涨落时的平方损失系数", y["t2_expected_coefficient"]),
           ("几何初态有定倍率时的四次损失系数", y["t4_expected_coefficient"])])
    gclock = read("ground_clock.json")["results"]
    table("ground-clock-table", "l r", ["检查", "报告值"],
          [("匹配钟子空间的能隙下界", gclock["clock_sector_gap_lower_bound"]),
           ("完整哈密顿量的第一能隙", gclock["full_first_gap"]),
           ("正确交换下的基态残差", gclock["ground_state_residual"]),
           ("关闭交换时暗态高于基态的能量", gclock["controls"]["no_exchange_dark_minus_ground"]),
           ("反号交换时暗态高于基态的能量", gclock["controls"]["opposite_exchange_sign_dark_minus_ground"]),
           ("失谐基态泄漏", gclock["broken_matching"][0]["ground_leakage_norm"]),
           ("单路径扰动基态泄漏", gclock["broken_matching"][1]["ground_leakage_norm"]),
           ("慢制备 $T=36$ 的泄漏", gclock["preparation"][-1]["loss"])])
    s = read("proper_length.json")
    g = s["gowdy"]
    table("ruler-check-table", "l rr", [r"长度分辨率 $\sigma$", r"端点一阶矩距极限", r"加密求积之差"],
          [(x["width"], x["normalized_moment_from_sharp_op_error"], x["quadrature_change_moment"]) for x in g["mollified"]],
          rf"二维旋转例的直接谱阈值差的最低样本本征值为 {number(s['rotating_two_level']['selected_naive_cumulative_difference_min_eigenvalue'])}。"
          rf"双极化中该值为 {number(g['selected_naive_cumulative_difference_min_eigenvalue'])}。双极化交点测量的归一化误差为 {number(g['sharp_normalization_op_error'])}，"
          rf"起点平移的协变误差为 {number(g['sharp_covariance_error'])}。")

if __name__ == "__main__":
    main()
