"""Native Jupyter controls for the verified Demo v2 export."""
from html import escape
from pathlib import Path
import json

from IPython.display import HTML, display
import ipywidgets as widgets

COLORS = {"link_prediction": "#007f79", "node_embedding": "#a35b00",
          "gnn": "#4c55b4", "other": "#667484"}
NAMES = {"common_neighbors": "Common Neighbors", "adamic_adar": "Adamic–Adar",
         "resource_allocation": "Resource Allocation", "local_path": "Local Path",
         "power_law_cn": "Power-law CN", "deepwalk": "DeepWalk", "node2vec": "node2vec",
         "node2vec_ep300": "node2vec (300 ep.)", "gcn": "GCN", "graphsage": "GraphSAGE",
         "random_baseline": "Random baseline"}
POSITIONS = {"A": (310, 166), "B": (310, 90), "C": (310, 242),
             "X": (105, 166), "Y": (515, 166), "D": (310, 29)}


def load_bundle():
    folder = Path(__file__).resolve().parent
    path = folder / "web/assets/demo.v1.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schemaVersion") != 1:
        raise ValueError(f"Expected demo schema v1 in {path}")
    walks = json.loads((folder / "walk_v3.json").read_text(encoding="utf-8"))
    if walks["splitFingerprint"] != data["provenance"]["splitFingerprint"]:
        raise ValueError("Walk probabilities use a different split from the demo bundle")
    data["walkTransitions"] = walks
    supplement = folder / "quick_v3.json"
    data["quickSupplement"] = {}
    if supplement.is_file():
        runs = json.loads(supplement.read_text(encoding="utf-8"))
        expected = (walks["splitFingerprint"], data["provenance"]["quickRunId"], "official", 0)
        actual = tuple(runs[key] for key in ("splitFingerprint", "quickRunId", "scenario", "seed"))
        if actual != expected:
            raise ValueError(f"Quick supplement does not match the demo bundle: {actual}")
        data["quickSupplement"] = {run["method"]: run for run in runs["runs"]}
    return data


def table(headers, rows):
    def line(values, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values) + "</tr>"

    return ("<table><thead>" + line(headers, "th") + "</thead><tbody>" +
            "".join(line(row, "td") for row in rows) + "</tbody></table>")


def board(body):
    return ('<section style="max-width:850px;color:#172338;background:#fff;'
            'border:1px solid #dbe3ef;border-radius:12px;padding:14px 18px;'
            'margin:8px 0;font:15px/1.5 system-ui,sans-serif">' + body + "</section>")


def caption(kind, message):
    return f"<p><strong>{escape(kind)}</strong> · {escape(message)}</p>"


def svg(body, label, width=620, height=275):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'role="img" aria-label="{escape(label)}" width="{width}" '
            'style="display:block;max-width:100%;height:auto;background:#f5f7fc;border-radius:8px">'
            f"{body}</svg>")


def graph(data, selected=(), paths=(), candidate=None):
    path_keys = {frozenset(edge) for edge in paths}
    lines = []
    for a, b in data["graph"]["trainEdges"]:
        x1, y1 = POSITIONS[a]
        x2, y2 = POSITIONS[b]
        active = frozenset((a, b)) in path_keys
        color, width = ("#263ba2", 4) if active else ("#a6b4ca", 2)
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>')
    if candidate:
        curve = {"B": "M290 147 Q235 128 290 105", "C": "M290 185 Q235 205 290 228"}[candidate]
        lines.append(f'<path d="{curve}" stroke="#667484" stroke-dasharray="5 5" fill="none"/>')
    for node in data["graph"]["nodes"]:
        key = node["key"]
        x, y = POSITIONS[key]
        fill, text = ("#263ba2", "white") if key in selected else ("#dde5f2", "#172338")
        lines.append(f'<circle cx="{x}" cy="{y}" r="21" fill="{fill}"/>'
                     f'<text x="{x}" y="{y}" text-anchor="middle" fill="{text}" font-weight="700">{key}</text>'
                     f'<text x="{x}" y="{y + 13}" text-anchor="middle" fill="{text}" font-size="10">{node["id"]}</text>')
    return svg("".join(lines), "六點訓練圖，實線為訓練邊，虛線為候選配對")


def dropdown(label, options, value):
    return widgets.Dropdown(description=label, options=options, value=value)


def steps(last):
    return widgets.IntSlider(description="步驟", min=0, max=last, continuous_update=False)


def controls(render, **fields):
    """Render beside independent chapter controls, with the same static renderer available for export."""
    output = widgets.HTML()

    def refresh(_=None):
        output.value = board(render(**{name: field.value for name, field in fields.items()}))

    for field in fields.values():
        field.observe(refresh, names="value")
    refresh()
    bar = widgets.Box(list(fields.values()),
                      layout=widgets.Layout(display="flex", flex_flow="row wrap", gap="8px"))
    return widgets.VBox([bar, output])


def dataset_panel(data, view="split", node="A"):
    d = data["dataset"]
    selected = next(n for n in data["graph"]["nodes"] if n["key"] == node)
    if view == "graph":
        return (caption("Train 實圖", "取自 Official 訓練圖的 6 個節點與 7 條邊。") +
                graph(data, [node]) + f'<p>{node}（ID {selected["id"]}）的完整 train degree 為 '
                f'{selected["trainDegree"]:,}。</p>')
    if view == "degree":
        bins = d["degreeBins"]
        maximum = max(b["count"] for b in bins)
        width = 560 / len(bins)
        bars = []
        for i, row in enumerate(bins):
            height = 120 * row["count"] / maximum
            active = row["lo"] <= selected["trainDegree"] < row["hiExclusive"]
            fill = "#a35b00" if active else "#4c55b4"
            bars.append(f'<rect x="{30+i*width}" y="{135-height}" width="{width-1}" height="{height}" fill="{fill}">'
                        f'<title>{row["lo"]}–{row["hiExclusive"]-1} · {row["count"]} 節點</title></rect>')
        bars.append(f'<text x="30" y="158">0</text><text x="500" y="158">{bins[-1]["hiExclusive"]} degree</text>')
        return (caption("Train 實圖", f'{d["numNodes"]:,} 個節點的度數分布，每箱寬 100。') +
                svg("".join(bars), "官方訓練圖度數分布", height=170) +
                f'<p>{node} 的 degree 為 {selected["trainDegree"]:,}。全圖平均 {d["trainMeanDegree"]:.2f}。</p>')
    rows = [(name, f'{row["pos"]:,}', "—" if row["neg"] is None else f'{row["neg"]:,}')
            for name, row in d["splitCounts"].items()]
    return (caption("Official", f'{d["numNodes"]:,} 個藥物節點 · {d["totalPositive"]:,} 條正邊 · 無節點特徵') +
            table(("切分", "正邊", "評估負樣本"), rows))


def metric_panel(data, step=2):
    toy = data["toys"]["metric"]
    negative, positive, k = toy["negative"], toy["positive"], toy["k"]
    cutoff = sorted(negative, reverse=True)[k-1]
    marks = []
    for value in negative:
        x = 30 + 560 * value
        fill = "#a35b00" if step >= 1 and value == cutoff else "#8399bc"
        marks.append(f'<circle cx="{x}" cy="54" r="5" fill="{fill}"/>')
    if step >= 1:
        x = 30 + 560 * cutoff
        marks.append(f'<line x1="{x}" y1="23" x2="{x}" y2="77" stroke="#a35b00"/>'
                     f'<text x="{x + 8}" y="26" fill="#754200">#{k} · {cutoff:.4f}</text>')
    result = ""
    if step == 2:
        hits = sum(value > cutoff for value in positive)
        rows = [(f"{value:.4f}", "命中" if value > cutoff else "平手" if value == cutoff else "未命中")
                for value in positive]
        result = table(("玩具正分", "判定"), rows) + f"<p><strong>Hits@{k} = {hits}/{len(positive)} = {hits/len(positive):.0%}</strong></p>"
    return (caption("教學示意", "正樣本的分數必須嚴格高於第 20 高的負樣本分數。") +
            svg("".join(marks), "30 個玩具負分", height=92) + result)


def pair_cards(step, steps, render):
    status = f"<h4 style='margin:0 0 10px'>{step + 1} / {len(steps)} · {steps[step]}</h4>"
    cards = "".join(
        f'<section aria-label="A–{candidate}" style="min-width:0;padding:10px;'
        'border:1px solid #dbe3ef;border-radius:8px">'
        f'<h3 style="margin:0 0 8px">A–{candidate}</h3>{render(candidate)}</section>'
        for candidate in ("B", "C")
    )
    return status + '<div style="display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px">' + cards + "</div>"


def saved_pair_score(data, method, candidate):
    pair = "A" + candidate
    scores = data["pairs"][pair]["scores"]
    supplemental = data["quickSupplement"].get(method)
    if supplemental:
        kinds = {"topology": "拓樸分數", "sigmoid": "sigmoid", "logit": "logit", "baseline": "基線分數"}
        epoch_counts = supplemental["completedEpochs"]
        schedule = " · ".join(f"{stage} {count} epochs" for stage, count in epoch_counts.items())
        meta = f'Official · valid · seed 0 · {kinds[supplemental["scoreKind"]]}'
        if schedule:
            meta += " · " + schedule
        return (caption("Quick 補跑實測", meta) +
                f'<p><strong>{supplemental["scores"][pair]:.6f}</strong></p>')
    if method not in scores:
        if method in {"deepwalk", "gcn"}:
            return caption("本次 Quick run 未執行", "已有模型實作與正式評估。這兩組案例沒有已保存的比較分數。")
        return caption("實測分數未匯出", "整體評估可在 Full Benchmark 查看。")
    kind = {"adamic_adar": "拓樸分數", "node2vec": "sigmoid", "graphsage": "logit"}[method]
    return (caption("Quick 實測", f"Official · valid · seed 0 · {kind}") +
            f"<p><strong>{scores[method]:.6f}</strong></p>")


AA_METHODS = [("Adamic–Adar", "aa"), ("Common Neighbors", "cn"), ("Resource Allocation", "ra"),
              ("Power-law CN", "power"), ("Local Path", "local_path")]
NODE_METHODS = [("node2vec", "node2vec"), ("DeepWalk", "deepwalk"), ("node2vec (300 ep.)", "node2vec_ep300")]
GNN_METHODS = [("GraphSAGE", "graphsage"), ("GCN", "gcn")]


def aa_panel(data, step=3, method="aa"):
    local_path = method == "local_path"
    method_slug = {"aa": "adamic_adar", "cn": "common_neighbors", "ra": "resource_allocation",
                   "power": "power_law_cn", "local_path": "local_path"}[method]
    steps = ("查看候選", "找到兩步路徑", "加入三步路徑規則", "檢視分數來源") if local_path else (
        "查看候選", "找到共同鄰居", "計算 X 的貢獻", "加總 X 和 Y")

    def render(candidate):
        terms = data["pairs"]["A" + candidate]["aaTerms"]
        neighbors = ("X", "Y")
        paths = [("A", n) for n in neighbors] + [(candidate, n) for n in neighbors]
        output = graph(data, ("A", candidate) + (neighbors if step else ()), paths if step else (), candidate)
        if step == 1:
            return output + caption("Train 實圖", "完整訓練圖的共同鄰居為 X、Y。")
        if local_path:
            if step >= 2:
                output += caption("方法規則", "分數為全 train 的兩步 walk 數 + 10⁻⁶ × 三步 walk 數。")
            return output + (saved_pair_score(data, method, candidate) if step == 3 else "")
        if step < 2:
            return output
        visible = terms[:step - 1]

        def weight(term):
            degree = term["degree"]
            return {"cn": 1, "aa": term["weight"], "ra": 1 / degree, "power": degree ** -.2}[method]

        output += table(("節點", "Train degree", "貢獻"),
                        [(key, term["degree"], f"{weight(term):.6f}")
                         for key, term in zip(neighbors, visible)])
        if step == 3:
            if method == "aa":
                output += saved_pair_score(data, "adamic_adar", candidate)
            else:
                output += caption("公式推導", f"完整 train 共同鄰居加總為 {sum(map(weight, terms)):.6f}。")
                if method_slug in data["quickSupplement"]:
                    output += saved_pair_score(data, method_slug, candidate)
        return output

    return caption("Train 實圖", dict((key, label) for label, key in AA_METHODS)[method]) + pair_cards(step, steps, render)


def walk_probabilities(walks, method, previous, current):
    state = walks["states"][f"{previous or '-'}:{current}"]
    config = walks["configs"][method]
    weights = {"first": 1, "back": 1 / config["p"], "near": 1, "out": 1 / config["q"]}
    normalizer = sum(count * weights[group] for group, count in state["counts"].items())
    visible = {key: weights[group] / normalizer if group else 0.0
               for key, group in state["visible"].items()}
    return visible, state["degree"]


def next_hop_panel(walks, method, step, candidate):
    if step == 0:
        previous, current, focus = None, "A", "X"
    elif step == 1:
        previous, current, focus = "A", "X", candidate
    else:
        previous, current, focus = "X", candidate, "D"
    probabilities, degree = walk_probabilities(walks, method, previous, current)
    rows = [(key + (" · 本步標示" if key == focus else ""), f"{probability:.3%}")
            for key, probability in probabilities.items() if probability or key == focus]
    hidden = degree - sum(probability > 0 for probability in probabilities.values())
    other = max(0.0, 1 - sum(probabilities.values()))
    if hidden:
        rows.append((f"圖外 {hidden} 個鄰居（合計）", f"{other:.3%}"))
    context = f"起點 {current}" if previous is None else f"上一跳 {previous} → {current}"
    return (caption("下一跳機率", f"{context} · 在完整 train 的 {degree} 個鄰居中選擇") +
            table(("可能的下一點", "機率"), rows))


def node_panel(data, step=3, method="node2vec"):
    walks = data["walkTransitions"]
    config = walks["configs"][method]
    settings = f'p={config["p"]:g}、q={config["q"]:g}'
    if method == "node2vec_ep300":
        settings += " · 正式 embedding 階段 300 epochs"
    steps = ("查看候選", "沿訓練邊走到候選", "檢查能不能再走到 D", "查看配對分數")

    def render(candidate):
        route = ["A"] if step == 0 else ["A", "X", candidate]
        if step >= 2 and candidate == "B":
            route.append("D")
        paths = list(zip(route, route[1:]))
        output = graph(data, tuple(dict.fromkeys([candidate, *route])), paths, candidate)
        if step:
            output += caption("教學示意", " → ".join(route) + (" · C 到 D 無直接訓練邊" if step >= 2 and candidate == "C" else ""))
        if step == 3:
            output += saved_pair_score(data, method, candidate)
        output += next_hop_panel(walks, method, step, candidate)
        return output

    return (caption("方法設定", settings) + pair_cards(step, steps, render) +
            "<p><small>表格是完整訓練圖上的理論轉移機率。"
            "圖外鄰居合併顯示，手選路線用來對照分支。</small></p>")


def gnn_panel(data, step=3, method="graphsage"):
    steps = ("查看候選", "查看各自的訓練鄰居", "查看一層更新規則", "查看配對分數")
    label = "GraphSAGE" if method == "graphsage" else "GCN"
    relation = ("分別轉換自身向量和鄰居平均，再合併。" if method == "graphsage"
                else "加入 self-loop，依兩端 degree 正規化後合併。")
    degrees = {node["key"]: node["trainDegree"] for node in data["graph"]["nodes"]}

    def render(candidate):
        neighbors = ("X", "Y", "D") if candidate == "B" else ("X", "Y")
        paths = [("A", "X"), ("A", "Y")] + [(candidate, node) for node in neighbors]
        output = graph(data, ("A", candidate) + (neighbors if step else ()), paths if step else (), candidate)
        if step >= 1:
            output += caption("Train 實圖", f"A 有 {degrees['A']:,} 個訓練鄰居，{candidate} 有 {degrees[candidate]:,} 個。")
        if step >= 2:
            output += caption("教學示意", relation)
        if step == 3:
            output += saved_pair_score(data, method, candidate)
        return output

    return caption("方法設定", label) + pair_cards(step, steps, render)


def aa_toy(data, method="aa"):
    toy = data["toys"]["weights"]
    if method == "local_path":
        return caption("教學示意", "P 與 Q 的兩步 walk 有 P → X → Q；三步 walk 有 P → X → Y → Q。")
    from math import log

    rows = []
    for i, degree in enumerate(toy["degrees"], 1):
        weight = {"cn": 1, "aa": 1 / log(degree), "ra": 1 / degree, "power": degree ** -toy["beta"]}[method]
        rows.append((i, degree, f"{weight:.4f}"))
    return (caption("教學示意", "三個共同鄰居的 degree 分別為 2、3、6。") +
            table(("共同鄰居", "degree", "貢獻"), rows))


def walk_toy(data, walk="node2vec"):
    toy = data["toys"]["walk"]
    bridge = (
        '<path d="M70 25L70 95L215 60Z M215 60H405 M405 60L550 25V95Z" '
        'fill="none" stroke="#94a7c4" stroke-width="3"/>'
        '<path d="M70 95L215 60" fill="none" stroke="#263ba2" stroke-width="5"/>'
        + "".join(
            f'<circle cx="{x}" cy="{y}" r="14" fill="#263ba2"/>'
            f'<text x="{x}" y="{y+5}" text-anchor="middle" fill="white">{i}</text>'
            for i, (x, y) in enumerate(((70, 25), (70, 95), (215, 60), (405, 60), (550, 25), (550, 95)))
        )
    )
    return (caption("教學示意", "兩個三角形用 2–3 相連。上一跳是 1→2，固定 p=1。") +
            svg(bridge, "遊走教學圖，上一跳從 1 到 2", height=124) +
            table(("下一點", f'{walk}（q={1 if walk == "deepwalk" else 4}）'),
                  [(node, f"{p:.1%}") for node, p in zip(toy["options"], toy[walk])]))


def gnn_toy(data, method="graphsage"):
    vector = data["toys"]["aggregation"][method]
    chain = ('<path d="M140 44H480" stroke="#94a7c4" stroke-width="3"/>' +
             "".join(f'<circle cx="{x}" cy="44" r="17" fill="#263ba2"/>'
                     f'<text x="{x}" y="49" text-anchor="middle" fill="white">{i}</text>'
                     for i, x in enumerate((140, 310, 480))))
    label = "GraphSAGE" if method == "graphsage" else "GCN"
    return (caption("教學示意", "0 — 1 — 2，使用 one-hot 輸入與單位權重，觀察中心點的一層更新。") +
            svg(chain, "三點鏈，節點 1 位於中央", height=88) +
            table(("方法", "中心節點 1 的輸出"),
                  [(label, "[" + ", ".join(f"{v:.3f}" for v in vector) + "]")]))


def show_supplement(renderer, data, interactive, **fields):
    """Keep optional teaching examples folded during the main comparison."""
    from functools import partial

    if not interactive:
        display(HTML("<details><summary>展開教學例</summary>" +
                     board(renderer(data, **{name: value for name, (_, value) in fields.items()})) +
                     "</details>"))
        return
    view = partial(renderer, data)
    section = controls(view, **{name: control for name, (control, _) in fields.items()})
    accordion = widgets.Accordion(children=[section], selected_index=None)
    accordion.set_title(0, "教學例 · 展開補充")
    display(accordion)


def reveal_panel(data, case="shared", threshold=True, shown=True):
    if not shown:
        return "<p>先猜哪個候選會排前面，再勾選「揭曉」。</p>"
    is_e = case == "disagreement"
    negative_key = "AE" if is_e else "AC"
    headers = ["模型", "A–B 正樣本", "A–E 負樣本" if is_e else "A–C 負樣本", "排序優先"]
    if threshold:
        headers += ["第 20 高負分", "A–B 命中"]
    rows = []
    for entry in data["quick"]["methods"]:
        method = entry["method"]
        left, right = (data["pairs"][key]["scores"][method] for key in ("AB", negative_key))
        cutoff = entry["threshold20"]
        row = [NAMES[method], f"{left:.6f}", f"{right:.6f}",
               "平手" if left == right else "A–B" if left > right else "A–" + negative_key[1]]
        if threshold:
            row += [f"{cutoff:.6f}", "命中" if left > cutoff else "未命中"]
        rows.append(row)
    extra = []
    for entry in data["quickSupplement"].values():
        left, right = (entry["scores"][key] for key in ("AB", negative_key))
        cutoff = entry["threshold20"]
        row = [NAMES[entry["method"]], f"{left:.6f}", f"{right:.6f}",
               "平手" if left == right else "A–B" if left > right else "A–" + negative_key[1]]
        if threshold:
            row += [f"{cutoff:.6f}", "命中" if left > cutoff else "未命中"]
        extra.append(row)
    details = ("<details><summary>查看其餘 Quick 補跑方法</summary>" +
               table(headers, extra) + "</details>") if extra else ""
    selected = next(row for row in data["cases"] if row["id"] == case)
    return (caption("Quick 實測", "Official · valid · seed 0。模型分數各自解讀。") +
            table(headers, rows) + details + (f'<p>{escape(selected["selection"])}。</p>' if is_e else "") +
            ("<p>門檻使用完整的 101,882 個 valid 負樣本。換候選時，門檻維持相同。</p>" if threshold else "") +
            f'<p><small>來源 <code>{escape(data["provenance"]["quickRunId"])}</code></small></p>')


def benchmark_panel(data, scenario="official", k=20):
    rows = [r for r in data["benchmark"] if r["scenario"] == scenario and r["k"] == k]
    official = {r["method"]: r for r in data["benchmark"] if r["scenario"] == "official" and r["k"] == k}
    captions = {"official": "OGB protein-target split", "edges0.5": "官方訓練邊減半，valid/test 沿用",
                "random": "重新分配正邊並重抽評估負例"}
    points, numbers = [], []
    for i, row in enumerate(rows):
        slug = row["method"]
        y = 18 + i * 24
        color = COLORS[row["family"]]
        points.append(f'<text x="12" y="{y+4}" font-size="12" fill="{color}">{NAMES[slug]}</text>')
        points.append(f'<line x1="178" x2="598" y1="{y}" y2="{y}" stroke="#e3e9f3"/>')
        mean, sd = row["meanPct"], row["sdPct"]
        if row["n"]:
            x, lo, hi = (178 + 4.2 * value for value in (mean, max(0, mean-sd), min(100, mean+sd)))
            if scenario != "official":
                ref = 178 + 4.2 * official[slug]["meanPct"]
                points.append(f'<circle cx="{ref}" cy="{y-4}" r="4" fill="white" stroke="{color}"/>')
            points.append(f'<line x1="{lo}" x2="{hi}" y1="{y}" y2="{y}" stroke="{color}" stroke-width="2"/>'
                          f'<circle cx="{x}" cy="{y}" r="4.5" fill="{color}"/>')
        precision = 4 if slug == "random_baseline" else 2
        fields = [NAMES[slug], f"{mean:.{precision}f} ± {sd:.{precision}f}" if row["n"] else "N/A", row["n"] or "—"]
        if scenario != "official":
            fields.append(f'{mean-official[slug]["meanPct"]:+.2f}' if row["n"] else "N/A")
        numbers.append(fields)
    points.append('<text x="178" y="280" font-size="11">0%</text><text x="575" y="280" font-size="11">100%</text>')
    headers = ["方法", f"Test Hits@{k} (%) · 平均 ± SD", "n"]
    if scenario != "official":
        headers.append("與 Official 差值 (pp)")
    note = "。空心點為 Official" if scenario != "official" else ""
    return (caption("Formal 實驗", f"{captions[scenario]} · seeds 0–4{note}") +
            svg("".join(points), f"Test Hits at {k} (%), {scenario}", height=290) + table(headers, numbers))


def show_chapter(renderer, data, interactive, **fields):
    """Show the final reference frame during static execution, and the starting controls live."""
    from functools import partial

    view = partial(renderer, data)
    if interactive:
        display(controls(view, **{name: control for name, (control, _) in fields.items()}))
    else:
        display(HTML(board(view(**{name: value for name, (_, value) in fields.items()}))))
