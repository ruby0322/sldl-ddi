
import {button,graph,tag} from "./graph.js";

const names={aa:"AA Family",node:"Node2Vec Family",gnn:"GNN Family"};
export const familySteps={aa:5,node:6,gnn:7};
const steps={
  aa:["選擇候選配對","找出共同鄰居","代入完整訓練圖的 degree","加總兩個貢獻","查看 Quick 排序"],
  node:["沿訓練邊走訪","比較遊走偏置","用 Skip-gram 學共現","凍結 128 維向量","Hadamard product → LinkMLP → sigmoid","查看 Quick 排序"],
  gnn:["查學得的節點 ID 向量","彙整鄰居訊息","合併自己的向量與鄰居平均","ReLU → 第二層卷積","取得 256 維的端點表示","Hadamard product → PairPredictor","查看 Quick 排序"],
};
const scorer={aa:"adamic_adar",node:"node2vec",gnn:"graphsage"};
const number=v=>v.toFixed(6);
function scores(data,scene) {
  const m=scorer[scene], b=data.pairs.AB.scores[m], c=data.pairs.AC.scores[m];
  return `<p>${tag("Quick 實測","quick")} <span class="note">Official · valid · seed 0</span></p>
    <p class="formula">A–B ${number(b)}　A–C ${number(c)}</p><p><strong>${b===c?"兩對平手":b>c?"A–B 排前面":"A–C 排前面"}</strong></p>`;
}
function weights(data,state) {
  const terms=data.pairs["A"+state.candidate].aaTerms;
  const selected=state.term;
  const filter=selected?terms.filter(t=>t.id===selected):terms;
  return `<div class="choices">${[["CN","cn"],["Adamic–Adar","aa"],["權重玩具例","toy"]].map(([label,k])=>button(label,"mode",k,state.mode===k)).join("")}</div>
    ${state.mode==="toy"?`<p>${tag("教學示意","toy")} 三個共同鄰居的權重</p><table><thead><tr><th>degree</th><th>CN</th><th>AA</th><th>RA</th><th>β=0.2</th></tr></thead><tbody>${data.toys.weights.degrees.map(d=>`<tr><td>${d}</td><td>1</td><td>${(1/Math.log(d)).toFixed(3)}</td><td>${(1/d).toFixed(3)}</td><td>${(d**-.2).toFixed(3)}</td></tr>`).join("")}</tbody></table><p class="note">Power-law CN 用 d⁻ᵝ，β=0 是 CN，β=1 是 RA。Local Path 用 M² + αM³（α=10⁻⁶）。</p>`:
     state.step===0?"<p>兩對都未出現在訓練邊中。可以先選 B 或 C 看共同鄰居。</p>":
     `<p>兩對在完整 train 的共同鄰居皆為 X 和 Y。</p>
     ${state.step>=2?`<div class="choices">${terms.map((t,i)=>button(i===0?"X":"Y","term",t.id,selected===t.id)).join("")}${button("全部","term",0,selected===null)}</div>
     <table><thead><tr><th>共同鄰居</th><th>train degree</th><th>貢獻</th></tr></thead><tbody>
     ${filter.map(t=>`<tr><td>${t.id}</td><td>${t.degree}</td><td class="numeric">${state.mode==="cn"?1:number(t.weight)}</td></tr>`).join("")}</tbody></table>`:""}
     ${state.step>=3?`<p class="formula">A–B = A–C = ${state.mode==="cn"?terms.length:number(terms.reduce((sum,t)=>sum+t.weight,0))}</p>`:""}`}
    ${state.step===4&&state.mode==="aa"?scores(data,"aa"):"" }`;
}
function walk(data,state) {
  const biased=state.mode!=="deepwalk", p=data.toys.walk[biased?"node2vec":"deepwalk"];
  if(state.step===0) return `<p>${tag("教學示意","toy")} 手選的合法訓練路線</p>
    <p class="formula">${state.candidate==="B"?"A → X → B → D":"A → X → C · 不能直接到 D"}</p>
    <p>沿連邊往前走，會看到共同鄰居之外的訊息。</p>`;
  if(state.step===1) return `<p>${tag("教學示意","toy")} 兩個三角形由 2–3 相連</p>
    <svg viewBox="0 0 420 103" role="img" aria-label="兩個三角形由 2 到 3 橋接，上一跳 1 到 2">
    <path d="M45 26L45 80L152 52Z M152 52H268 M268 52L375 26V80Z" fill="none" stroke="#a1b1ca" stroke-width="3"/>
    <path class="active-edge" d="M45 80L152 52"/>
    ${[[45,26],[45,80],[152,52],[268,52],[375,26],[375,80]].map(([x,y],i)=>`<g><circle cx="${x}" cy="${y}" r="13" fill="${i===2?"#263ba2":"#647592"}"/><text x="${x}" y="${y+4}" text-anchor="middle" fill="white">${i}</text></g>`).join("")}</svg>
    <div class="choices">${button("DeepWalk · q=1","mode","deepwalk",!biased)}${button("node2vec · q=4","mode","biased",biased)}</div>
    <p class="formula">1 → 2　下一點 0 / 1 / 3<br>${p.map(x=>(100*x).toFixed(1)+"%").join(" / ")}</p>`;
  if(state.step===5) return scores(data,"node");
  return `<p>${tag("教學示意","toy")}</p><p>${["遊走視窗中的共同出現，提供 Skip-gram 的訓練訊號。","用節點 ID 查凍結的 128 維向量。","兩個向量逐元素相乘，三層 MLP 的輸出經 sigmoid 得到排序分數。"][state.step-2]}</p>
    <div class="formula">${["Walk → Context → Skip-gram","ID A → zₐ　　ID "+state.candidate+" → z"+state.candidate,"zₐ ⊙ z"+state.candidate+" → LinkMLP → sigmoid"][state.step-2]}</div>`;
}
function aggregation(data,state) {
  const gcn=state.mode==="gcn";
  const n=data.graph.nodes.find(n=>n.key===state.candidate);
  if(state.step===6&&!gcn) return scores(data,"gnn");
  return `<div class="choices">${button("GraphSAGE","mode","sage",!gcn)}${button("GCN","mode","gcn",gcn)}</div>
    <p>${tag("教學示意","toy")}</p>
    ${state.step<3?`<p class="formula">${gcn?"自環與鄰居經度數正規化，共用一組權重。":"自身向量與鄰居均值各有一組權重。"}</p>
    <p>${n.key} 的 train degree 為 ${n.trainDegree}。圖上顯示 ${n.key==="B"?"X、Y、D 和其餘 "+(n.trainDegree-3):"X、Y 和其餘 "+(n.trainDegree-2)} 個鄰居。</p>
    <p class="note">三點鏈 0 — 1 — 2，one-hot 輸入及單位權重。中心節點更新後如下。</p>
    <p class="formula">[${data.toys.aggregation[gcn?"gcn":"graphsage"].map(x=>Number(x.toFixed(3))).join(", ")}]</p>`:
    `<p class="formula">${state.step===3?"第一層 → ReLU → 第二層":state.step===4?"hₐ、h"+state.candidate+" ∈ ℝ²⁵⁶":"hₐ ⊙ h"+state.candidate+" → PairPredictor → logit"}</p>
    <p class="note">${gcn?"GCN 公式展示。本案例的 Quick run 提供 GraphSAGE 分數。":"使用兩端點的表示打分。評估時 dropout 關閉。"}</p>`}`;
}
export function family(data,state) {
  const scene=state.scene, target=state.candidate, step=state.step;
  const paths=scene==="node"&&step===0?[["A","X"],["X",target],...(target==="B"?[["B","D"]]:[])]:
    scene==="aa"&&step>=1?[["A","X"],["A","Y"],[target,"X"],[target,"Y"]]:
    scene==="gnn"&&step>=1?[[target,"X"],[target,"Y"],...(target==="B"?[["B","D"]]:[])]:[];
  const selected=state.term?[state.term===82?"X":"Y"]:[target,"A"];
  const walker=scene==="node"&&step===0?["A","X",target,...(target==="B"?["D"]:[])]:[];
  return `<div class="grid"><section class="panel"><div class="panel-head"><h2>同一張訓練圖</h2>${tag("Train 實圖","real")}</div>
    ${graph(data,{candidate:target,selected,paths,walker})}<div class="choices">${["B","C"].map(k=>button("查看 A–"+k,"candidate",k,target===k)).join("")}</div>
    ${scene==="aa"?`<p class="note">先猜哪個候選排前面，最後一起揭曉。</p><div class="choices">${["B","C","平手"].map(k=>button(k,"vote",k,state.vote===k)).join("")}</div>`:""}
    </section><section class="panel"><h2>${names[scene]}</h2>
    <p class="note">步驟 ${step+1} / ${familySteps[scene]} · ${steps[scene][step]}</p>
    ${scene==="aa"?weights(data,state):scene==="node"?walk(data,state):aggregation(data,state)}</section></div>`;
}
