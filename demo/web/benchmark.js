
import {button,tag,escape} from "./graph.js";

const labels={common_neighbors:"Common Neighbors",adamic_adar:"Adamic–Adar",resource_allocation:"Resource Allocation",
  local_path:"Local Path",power_law_cn:"Power-law CN",deepwalk:"DeepWalk",node2vec:"node2vec",node2vec_ep300:"node2vec (300 ep.)",
  gcn:"GCN",graphsage:"GraphSAGE",random_baseline:"Random baseline"};
const scenarios={official:"Official","edges0.5":"Edges 0.5",random:"Random"};
const notes={official:"OGB protein-target split。使用完整官方測試集。",
  "edges0.5":"官方訓練邊減半至 533,956 條。沿用官方 valid 和 test。",
  random:"重新分配正樣本並重抽評估負樣本。差值反映整組評估情境的變動。"};
const colors={link_prediction:"--aa",node_embedding:"--n2v",gnn:"--gnn",other:"--other"};
const focus=new Set(["adamic_adar","node2vec","graphsage"]);

function whisker(row,reference=false) {
  const lo=Math.max(0,row.meanPct-row.sdPct), hi=Math.min(100,row.meanPct+row.sdPct);
  return `<span class="whisker" style="--start:${lo}%;--width:${hi-lo}%"></span>
    <span class="dot ${reference?"reference":""}" style="--at:${row.meanPct}%"></span>`;
}
export function benchmark(data,state) {
  const current=data.benchmark.filter(r=>r.k===state.k&&r.scenario===state.scenario);
  const official=new Map(data.benchmark.filter(r=>r.k===state.k&&r.scenario==="official").map(r=>[r.method,r]));
  const compare=state.scenario!=="official";
  return `<section class="panel"><div class="panel-head"><h2>Test Hits@${state.k} (%)</h2>${tag("Formal 實驗","real")}</div>
  <div class="choices">${Object.entries(scenarios).map(([id,caption])=>button(caption,"scenario",id,state.scenario===id)).join("")}
    ${[10,20,50].map(k=>button("Hits@"+k,"k",k,state.k===k)).join("")}</div>
  <p class="note">${notes[state.scenario]}　平均 ± 樣本標準差。${compare?"空心點為 Official，實心點為 "+scenarios[state.scenario]+"。":""}</p>
  <div class="table-scroll"><table class="bench-table"><thead><tr><th>方法</th><th class="chart-col"><div class="tick-head"><span>0</span><span>25</span><span>50</span><span>75</span><span>100%</span></div></th><th>平均 ± SD</th><th>n</th>${compare?"<th>差值 (pp)</th>":""}</tr></thead><tbody>
  ${current.map(r=>{
    const ref=official.get(r.method), precision=r.method==="random_baseline"?4:2;
    const delta=r.meanPct-ref.meanPct;
    return `<tr class="${focus.has(r.method)?"focus-method":""}"><td><strong style="color:var(${colors[r.family]})">${labels[r.method]}</strong></td>
      <td><div class="track" style="--series:var(${colors[r.family]})" aria-hidden="true">
       ${compare&&r.n?`<span class="connector" style="--start:${Math.min(r.meanPct,ref.meanPct)}%;--width:${Math.abs(delta)}%"></span>`:""}
       ${compare?whisker(ref,true):""}${r.n?whisker(r):""}</div></td>
       <td class="numeric">${r.n?r.meanPct.toFixed(precision)+" ± "+r.sdPct.toFixed(precision):"N/A"}</td>
       <td class="numeric">${r.n||"—"}</td>${compare?`<td class="numeric">${r.n?(delta>=0?"+":"")+delta.toFixed(2):"N/A"}</td>`:""}</tr>`;
   }).join("")}</tbody></table></div>
   ${state.k===20&&state.scenario==="official"?'<p class="note" style="margin:.5rem 0 0">GraphSAGE 的均值最高。AA 和 node2vec 的均值接近，seed 間的波動不同。</p>':""}
   <details class="sources"><summary>資料來源與切分指紋</summary><p>OGB ogbl-ddi · Hu et al., NeurIPS 2020。資料源自 DrugBank · Wishart et al., Nucleic Acids Research 2018。</p>
   <p>已保存的 135 份 <code>results/…/metrics.json</code>；每格 seeds 0–4。Official 指紋 <code>${escape(data.provenance.splitFingerprint)}</code>。</p>
   <a href="./assets/demo.v1.json" download>下載含來源雜湊的展示資料</a></details></section>`;
}
