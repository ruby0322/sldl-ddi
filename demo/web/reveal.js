
import {button,tag,escape} from "./graph.js";
const labels={adamic_adar:"Adamic–Adar",node2vec:"node2vec",graphsage:"GraphSAGE"};
const kinds={topology:"拓樸分數",sigmoid:"sigmoid",logit:"logit"};
export function reveal(data,state) {
  const isE=state.caseId==="disagreement", b=data.pairs.AB, c=data.pairs[isE?"AE":"AC"];
  const target=isE?"E":"C";
  if(!state.revealed) return `<section class="panel"><h2>A–B 還是 A–C？</h2><p>三種方法已經打分。揭曉後可以比對你的猜測。</p>
    <button class="primary" data-action="step" data-value="1">揭曉分數與標籤</button></section>`;
  return `<section class="panel"><div class="panel-head"><h2>同一個正樣本，兩個對照</h2>${tag("Quick 實測","quick")}</div>
    <div class="choices">${button("主案例 · C","case","shared",!isE)}${button("分歧案例 · E","case","disagreement",isE)}</div>
    <p>A–B 是留出的已知交互作用。A–${target} 是驗證負樣本。${isE?" A–E 在訓練圖的共同鄰居為空。":state.vote?" 你的猜測："+escape(state.vote)+"。":""}</p>
    <div class="table-scroll"><table><thead><tr><th>方法</th><th>A–B · 正</th><th>A–${target} · 負</th><th>二選一排序</th>${state.step===2?"<th>第 20 高負分</th><th>A–B 命中</th>":""}</tr></thead><tbody>
    ${data.quick.methods.map(m=>{
      const pos=b.scores[m.method], neg=c.scores[m.method], t=m.threshold20;
      return `<tr><td><strong>${labels[m.method]}</strong> <span class="note">${kinds[m.scoreKind]}</span></td>
        <td class="numeric">${pos.toFixed(6)}</td><td class="numeric">${neg.toFixed(6)}</td>
        <td>${pos===neg?"平手":pos>neg?"A–B":"A–"+target}</td>
        ${state.step===2?`<td class="numeric">${t.toFixed(6)}</td><td>${pos>t?"命中":"未命中"}</td>`:""}</tr>`;}).join("")}</tbody></table></div>
    ${state.step===2?`<p class="callout">主案例的兩個學習模型都把 A–B 排前面。用完整的 101,882 個 valid 負樣本評估時，A–B 低於三個模型各自的第 20 高負分。</p>`:
      `<div class="choices">${button("顯示完整 valid 負樣本門檻","step",2)}</div>`}
    ${isE?`<p class="note">${escape(data.cases.find(row=>row.id==="disagreement").selection)}。此例專為展示分歧挑選。</p>`:""}
    <details class="sources"><summary>分數來源 · Official / valid / seed 0</summary>
      <p><code>${escape(data.provenance.quickRunId)}</code> · node2vec 10 + 30 epochs · GraphSAGE 5 epochs。各模型的分數尺度各自解讀。</p></details></section>`;
}
