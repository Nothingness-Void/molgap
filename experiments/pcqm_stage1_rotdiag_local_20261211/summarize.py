"""Apply the pre-registered rules to t*_result.json -> decision.json and summary.md."""
from common import HERE, load, save


def pp(x):
    return f"{100 * x:.1f}%"


def pts(x):
    return f"{100 * x:+.1f}"


def interval(v, scale=100, digits=1):
    return f"[{scale * v[0]:.{digits}f}, {scale * v[1]:.{digits}f}]"


def mev(arm):
    return f"{arm['delta_meV']:+.2f} meV（CI [{arm['ci95'][0]:+.2f}, {arm['ci95'][1]:+.2f}]）"


def main():
    t1, t2, t3, t5, t6, t7, t8, t12 = (load(f"t{k}_result.json") for k in (1, 2, 3, 5, 6, 7, 8, 12))
    t10, t12b = load("t10_result.json"), load("t12b_result.json")
    rho = t12["rho"]["value"]
    s_label = t10["S_label"]["median_abs_meV"]["value"]
    grade = lambda x: "强" if x >= 50 else "弱" if x <= 10 else "中等"  # noqa: E731
    d_verdict = f"{grade(s_label)}（近似，仅 xTB）"
    v = t7["validity"]
    if not v["passed"]:
        save("decision.json", dict(valid=False, validity=v))
        (HERE / "summary.md").write_text(f"有效性检查未通过，不判定：{v}\n", encoding="utf-8")
        return
    L = 100 * t1["L"]["value"]
    ece = t6["valley_spd3"]["ece"]["value"]
    radius = {k: r["e_M1_minus_e_r"]["value"] for k, r in t2["curve"].items()}
    best_r = max(radius, key=radius.get)
    gap5 = t5["dev_minus_train"]["rotatable"]["value"]
    gap3 = t3["a_min_minus_m1"]["value"]

    b = dict(L_ge_8=L >= 8, t2_radius_beats_m1_by_3=radius[best_r] >= 0.03, t5_gap_ge_5=gap5 >= 0.05,
             t3_a_min_beats_m1_by_5=gap3 >= 0.05)
    a = dict(L_le_3=L <= 3, ece_le_005=ece <= 0.05, no_t2_radius_beats_by_3=radius[best_r] < 0.03,
             t5_gap_lt_5=gap5 < 0.05)
    other_b = any(v for k, v in b.items() if k != "L_ge_8")
    if any(b.values()):
        verdict = "(b) M1 可学不足"
    elif all(a.values()):
        verdict = "(a) 随机性主导"
    elif 3 < L < 8 and not other_b:
        verdict = "部分可学，要训练实验确认"
    else:
        verdict = "(a)(b) 都不成立，规则未覆盖"

    arm3 = {k: t7["c1"][f"3_m1_top_peak|{k}"] for k in ("all", "spd3")}
    big = lambda x: abs(x["delta_meV"]) >= 1 and (x["ci95"][0] > 0 or x["ci95"][1] < 0)  # noqa: E731
    better = lambda x: x["delta_meV"] <= -1 and x["ci95"][1] < 0  # noqa: E731
    t8_arms = {k: t8["arms"][k]["vs_pairwise_k8"] for k in ("pairwise_k128", "joint_k8", "joint_k32", "joint_k128")}
    c = dict(t7_arm3_all=big(arm3["all"]), t7_arm3_spd3=big(arm3["spd3"]),
             t8_k128_pairwise=better(t8_arms["pairwise_k128"]),
             t8_joint=any(better(t8_arms[k]) for k in t8_arms if k.startswith("joint")), rho_lt_05=rho < 0.5)
    c_verdict = "触发" if any(x for x in c.values() if x) else "未触发（ρ 缺失，不能排除）"

    save("decision.json", dict(
        valid=True, validity=v, main_verdict=verdict, L_points=L, a_conditions=a, b_conditions=b,
        c_usage=dict(verdict=c_verdict, conditions=c), d_label=dict(verdict=d_verdict, S_label_meV=s_label,
                     control_verdict=grade(t10["S_label_control_both_relaxed"]["median_abs_meV"]["value"])),
        random_floor_meV=dict(value=t10["random_floor_meV"], control=t10["random_floor_meV_control"]), t1_sample_insufficient=t1["sample_insufficient"]))

    yes = lambda x: "成立" if x else "不成立"  # noqa: E731
    ph = load("posthoc_result.json")
    cur = t2["curve"]
    fs = load("fseed_result.json")
    e = t1["e_M1_all_dev"]
    cls = t1["e_M1_by_class"]
    bc = t1["by_class"]
    c1, m3 = t7["c1"], t7["m3_k8"]
    m = t5["splits"]
    inf = t5["informational_matched"]
    vs = t6["valley_spd3"]
    s34 = t6["spd34"]
    lines = [
        "# 可旋转对误差归因（本地诊断，2026-12-11）",
        "",
        f"**主判定（按预设规则）：{verdict}，但很勉强。** (c) C1 用法：{c_verdict}（靠 ρ = {rho:.2f}）。(d) 标签依赖：字面口径{d_verdict}，对照口径{grade(t10['S_label_control_both_relaxed']['median_abs_meV']['value'])}（只有对照在量翻转本身，见第 3 点）。随机性下限粗估 {t10['random_floor_meV']:.0f} meV（对照 {t10['random_floor_meV_control']:.0f}）。",
        "",
        f"有效性：C1 基线 {v['c1_base']:.3f}（要求 91.676±0.3），可旋转对换真值 {v['c1_arm4a']:.3f}（74.07±0.3），通过。",
        "",
        "## 读结论前要知道的三点",
        "",
        f"1. **(b) 的证据强弱参半。** 按预设规则成立的只有 T5：差 {100 * gap5:.1f}，CI "
        f"{interval(t5['dev_minus_train']['rotatable']['ci95'])} 不跨 5。L 的 CI {interval(t1['L']['ci95'])} 盖过 8，"
        f"sp2–sp3 单独的 L 为 {100 * t1['L_by_class']['sp2_sp3']:.1f}。反方向：仅在事后口径下（把“M1 选谷”改为质量最大的谷，"
        f"不进判定），e_M1 {pp(ph['e_mass']['dev']['value'])}、L {100 * ph['L_mass']:.1f}、T5 差 "
        f"{100 * ph['dev_minus_train']['value']:.1f}（配平后 {100 * ph['dev_minus_train_matched']:.1f}），低于 5。"
        "T2、T3 都没有显示 M1 落后于简单方法。",
        f"2. **(c) 两条判据含义不同。** 只留 M1 最高峰让 C1 变差 {arm3['all']['delta_meV']:.2f} meV（C1 在利用第二个峰，不算用法问题）。"
        f"ρ = {rho:.2f} < 0.5 才支持“C1 对翻转反应不足”；但 xTB 的 Δ 本身有误差（g0 与 DFT 标签相关 {t10['regression']['pearson_r']:.2f}），"
        "误差会把斜率压低；主口径里 Δ 含整个分子的放松，C1 只换了穿过该键的原子对，两边也不对等（对照口径消掉大部分，ρ 仍 <0.5）。这是弱证据。加大 K 和联合采样都只好约 0.2 meV。",
        f"3. **清单定义的 Δ 混进了几何放松。** 只放松、不翻转，xTB gap 中位就变 {t10['median_relaxation_only_xtb_meV']:.0f} meV，"
        f"翻转后是 {t10['raw_median_abs_xtb_meV']:.0f} meV。对照口径（两边都放松）下 S_label "
        f"{t10['S_label_control_both_relaxed']['median_abs_meV']['value']:.0f} meV（{grade(t10['S_label_control_both_relaxed']['median_abs_meV']['value'])}），"
        f"随机性下限 {t10['random_floor_meV_control']:.0f} meV。对照不进判定。",
        "",
        "## (a)/(b) 用到的数字",
        "",
        "| 条件 | 数字（百分点的 CI 按分子重抽） | (a) | (b) |",
        "|---|---|---|---|",
        f"| L = e_M1 − f | e_M1 {pp(e['value'])} {interval(e['ci95'])}，f {pp(t1['far']['f'])} "
        f"{interval(t1['far']['f_ci95'])}，L {L:.1f} {interval(t1['L']['ci95'])} | ≤3：{yes(a['L_le_3'])} | ≥8："
        f"{yes(b['L_ge_8'])} |",
        f"| T6 ECE | {ece:.4f} {interval(vs['ece']['ci95'], 1, 4)} | ≤0.05：{yes(a['ece_le_005'])} | — |",
        f"| T2 最好半径 | {best_r}：e_r {pp(cur[best_r]['e_r']['value'])}，同批 e_M1 "
        f"{pp(cur[best_r]['e_M1_same_pairs']['value'])}，e_M1−e_r {pts(radius[best_r])} | 无 ≥3："
        f"{yes(a['no_t2_radius_beats_by_3'])} | 有 ≥3：{yes(b['t2_radius_beats_m1_by_3'])} |",
        f"| T5 dev−训练 | 训练 {pp(m['train50k']['rotatable']['e_M1']['value'])}，dev "
        f"{pp(m['dev']['rotatable']['e_M1']['value'])}，差 {pts(gap5)} "
        f"{interval(t5['dev_minus_train']['rotatable']['ci95'])} | <5：{yes(a['t5_gap_lt_5'])} | ≥5："
        f"{yes(b['t5_gap_ge_5'])} |",
        f"| T3 a_min−M1 命中 | a_min {pp(t3['a_min']['value'])}，M1 {pp(t3['m1_valley_hit']['value'])}，差 "
        f"{pts(gap3)} {interval(t3['a_min_minus_m1']['ci95'])} | — | ≥5：{yes(b['t3_a_min_beats_m1_by_5'])} |",
        "",
        "## (c) 用到的数字（负值 = 误差下降）",
        "",
        f"- T7 只留 M1 最高峰，C1：全部可旋转对 {mev(arm3['all'])}；只换 SPD3 {mev(arm3['spd3'])}。"
        f"判据 |差|≥1 且 CI 不跨 0：{yes(c['t7_arm3_all'] or c['t7_arm3_spd3'])}。",
        f"- T8（M3，比逐对 K=8）：逐对 K=128 {mev(t8_arms['pairwise_k128'])}；联合 K=8 {mev(t8_arms['joint_k8'])}；"
        f"联合 K=128 {mev(t8_arms['joint_k128'])}。判据好 ≥1 meV：{yes(c['t8_k128_pairwise'] or c['t8_joint'])}。",
        f"- T12：ρ（Δpred 对 Δ 的斜率）{rho:.2f} [{t12['rho']['ci95'][0]:.2f}, {t12['rho']['ci95'][1]:.2f}]，相关系数 "
        f"{t12['fit']['pearson_r']['value']:.2f}（{t12['molecules']} 个分子）。判据 <0.5：{yes(c['rho_lt_05'])}。对照口径 ρ "
        f"{t12['control']['fit']['slope']['value']:.2f}，相关 {t12['control']['fit']['pearson_r']['value']:.2f}。",
        "",
        "## (d) 和随机性下限",
        "",
        f"- S_label = |Δ| 中位数 {s_label:.0f} meV，CI [{t10['S_label']['median_abs_meV']['ci95'][0]:.0f}, "
        f"{t10['S_label']['median_abs_meV']['ci95'][1]:.0f}]；≥50 强，≤10 弱。判定：{d_verdict}。",
        f"- 换算口径：g0 对 DFT 标签回归斜率 {t10['regression']['g0_on_label_slope_b']:.2f}，Δ 除以它。反向回归（斜率 "
        f"{t10['regression']['label_on_g0_slope_s']:.2f}，Δ 乘它）得 {t10['S_label_slope_on_g0']['median_abs_meV']['value']:.0f} meV，"
        f"CI 下限 {t10['S_label_slope_on_g0']['median_abs_meV']['ci95'][0]:.0f}，贴着 50。",
        f"- 随机性下限 f × |Δ| 平均 = {t10['f_T1']:.3f} × {t10['S_label']['mean_abs_meV']['value']:.0f} = "
        f"{t10['random_floor_meV']:.1f} meV。很粗：f 是选谷错误率，|Δ| 是 xTB 值。",
        f"- {t10['molecules']} 个分子成功，{t10['failed']} 个因断键丢弃；二面角偏离目标超过 15° 的 {t10['dihedral_off_target_over_15deg']} 个。",
        "",
        "## 其他结果",
        "",
        f"- T7 上限：G_peak = {t7['G_peak_meV']:.2f} meV（选对峰）；选错峰 C1 {mev(c1['2_other_peak|all'])}；"
        f"M3 选对峰 {mev(m3['1_true_peak|all'])}。两峰对占可旋转对 "
        f"{pp(t7['pairs']['two_peak_pairs'] / t7['pairs']['rot_pairs'])}。",
        f"- T1：远距等价对 {t1['far']['pairs']}（含远距对的等价组 {t1['groups_with_far_pair']}），q {pp(t1['far']['q'])}；"
        f"近距组 q {pp(t1['near']['q'])}。M1 对远距等价对的 JS {t1['m1_js_nats']['far_mean']:.2e}。"
        f"有远距伙伴的对上 e_M1 {pp(t1['e_M1_on_dev_torsions_with_far_partner']['value'])}"
        f"（{t1['e_M1_on_dev_torsions_with_far_partner']['molecules']} 个 dev 分子，样本小；同一批分子上的 L 约 "
        f"{100 * (t1['e_M1_on_dev_torsions_with_far_partner']['value'] - t1['far']['f']):.0f}）。",
        f"- 分类（sp3–sp3 / sp2–sp3）：e_M1 {pp(cls['sp3_sp3']['e_M1']['value'])} / "
        f"{pp(cls['sp2_sp3']['e_M1']['value'])}；f {pp(bc['sp3_sp3']['far']['f'])} / {pp(bc['sp2_sp3']['far']['f'])}；"
        f"L {100 * t1['L_by_class']['sp3_sp3']:.1f} / {100 * t1['L_by_class']['sp2_sp3']:.1f}；离谷边界 ±5° 内 "
        f"{pp(cls['sp3_sp3']['share_within_5deg_of_boundary'])} / "
        f"{pp(cls['sp2_sp3']['share_within_5deg_of_boundary'])}。",
        "- T2 e_r（r=1..4）：" + "，".join(pp(r["e_r"]["value"]) for r in cur.values())
        + f"；覆盖率 {pp(cur['r1']['coverage_with_backoff'])}（r=4 精确匹配 {pp(cur['r4']['coverage_exact_radius'])}）。",
        f"- T3 平均对数似然：MMFF Boltzmann {t3['mean_loglik_boltzmann']['value']:.3f}，M1 "
        f"{t3['mean_loglik_m1']['value']:.3f}。",
        f"- T5 刚性对 e_M1 训练/dev {pp(m['train50k']['rigid']['e_M1']['value'])}/"
        f"{pp(m['dev']['rigid']['e_M1']['value'])}；可旋转 MAE {m['train50k']['rotatable']['mae_A']['value']:.3f}/"
        f"{m['dev']['rotatable']['mae_A']['value']:.3f} Å。按 (重原子数, 键类) 配平后的差 "
        f"{pts(inf['dev_minus_train'])}（事后补充，不进判定）。",
        f"- T6（SPD3+4）：NLL {s34['nll_nats']['value']:.3f}；50/80/90% 区间覆盖 "
        + "/".join(pp(x["value"]) for x in s34["hdi_coverage"].values())
        + f"；top-1/top-2 峰命中(±1) {pp(s34['top1_peak_hit_pm1']['value'])}/{pp(s34['top2_peak_hit_pm1']['value'])}；"
        f"真值峰质量 {s34['mass_of_true_peak']['value']:.3f}。Brier {vs['brier']['value']:.3f}，与 T2 r=4 频率相关 "
        f"{vs['corr_with_t2_r4_frequency']:.3f}。",
        f"- T12b：刚性翻转一根键，C1 |Δpred| 中位数 {t12b['median_abs_delta_pred_meV']['value']:.1f} meV"
        f"（{t12b['molecules']} 个分子，可能有原子碰撞）；用 xTB 放松后的几何是 {t12['median_abs_delta_pred_meV']:.1f} meV。",
        f"- f_seed（obabel --gen3d 跑 5 次，确认随机）：两次运行间选谷不一致率 q {pp(fs['q']['value'])}，f_seed "
        f"{pp(fs['f_seed']['value'])} {interval(fs['f_seed']['ci95'])}；{fs['molecules']} 个分子、{fs['pairs']} 对，失败 "
        f"{fs['failed']} 个。只描述生成器自身的随机性，不进判定。",
        "",
        "## 限制",
        "",
        "- tblite 装不进 .venv；T10 改用仓库外独立环境里的 xtb 6.8.0 命令行（GFN2）。氢原子由 RDKit 补上，再固定重原子做 xTB 放松。",
        "- openbabel 自带的片段库是 Windows 换行，字节偏移错位（约一半分子失败或崩溃）。只在临时副本里改回 Unix 换行后重跑，"
        "改动前的结果作废。",
        "- T8 用无 dropout（M1 输出头没有 dropout）。联合采样只是粗代理：同一根键上各取代基对并不同时变短或变长，"
        "不显著不代表相关采样无用。",
        "- f 只来自带对称性的分子，且假设两次标签独立同分布、两态；谷有三个，边界对 sp2–sp3 不友好。",
        "- T5 的训练行是前 50,000 行，分子组成与 dev 不同。",
        "- 谷类指标（e_M1、ECE、T2、T3、T5）只算 SPD3；清单的 SPD4 联合谷没做，一个距离解不出两个二面角。",
        "- T7 第 4 种拆成两项：全部可旋转对换真值（有效性检查）和只换两峰对（第 1–3 种的对照）。",
        "- T12b 第一次运行因末端键没有第四个原子而中断；改为只从两端都有重原子邻居的键里抽，改动时还没有任何结果。",
        "- T10/T12 的定义在补充预注册里，跑之前写好；原预注册没有改。",
        "",
    ]
    (HERE / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(verdict, "| c:", c_verdict, "| L", round(L, 2))


if __name__ == "__main__":
    main()
