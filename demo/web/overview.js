
import {button,graph,tag} from "./graph.js";
const integer = new Intl.NumberFormat("en");
export function overview(data,state) {
  const d=data.dataset, node=data.graph.nodes.find(n=>n.key===state.inspect);
  const max=Math.max(...d.degreeBins.map(b=>b.count)), w=560/d.degreeBins.length;
  const histogram=`<svg viewBox="0 0 600 168" role="img" aria-label="訓練圖 degree 分布，共 ${d.numNodes} 個節點">
    <path d="M20 132H580" stroke="#b4c1d4"/>
    ${d.degreeBins.map((b,i)=>{const h=b.count/max*104;return `<rect x="${20+i*w}" y="${132-h}" width="${w-1}" height="${h}" fill="${node&&node.trainDegree>=b.lo&&node.trainDegree<b.hiExclusive?"#b36b00":"#4056bd"}"><title>${b.lo}–${b.hiExclusive-1} 度 · ${b.count} 個節點</title></rect>`;}).join("")}
    <text x="20" y="152" fill="#526179" font-size="12">0</text><text x="580" y="152" text-anchor="end" fill="#526179" font-size="12">${d.degreeBins.at(-1).hiExclusive} degree</text></svg>`;
  return `<div class="grid"><section class="panel"><div class="panel-head"><h2>${state.step===2?"局部訓練圖":"資料規模與切分"}</h2>${tag("Official","real")}</div>
    ${state.step===2?graph(data,{inspect:true,selected:[state.inspect]}):`<div class="stats">
    <div class="stat"><strong class="number">${integer.format(d.numNodes)}</strong><span>藥物節點</span></div>
    <div class="stat"><strong class="number">${integer.format(state.step===0?d.totalPositive:d.splitCounts.train.pos)}</strong><span>${state.step===0?"完整資料正邊":"訓練正邊"}</span></div>
    <div class="stat"><strong class="number">${d.trainMeanDegree.toFixed(2)}</strong><span>平均訓練 degree</span></div></div>
    <div class="stack" aria-hidden="true">${Object.values(d.splitCounts).map(x=>`<span style="width:${100*x.pos/d.totalPositive}%"></span>`).join("")}</div>
    <table><thead><tr><th>切分</th><th>正邊</th><th>評估負樣本</th></tr></thead><tbody>
    ${Object.entries(d.splitCounts).map(([k,v])=>`<tr><td>${k}</td><td class="numeric">${integer.format(v.pos)}</td><td class="numeric">${v.neg===null?"—":integer.format(v.neg)}</td></tr>`).join("")}</tbody></table>`}</section>
    <section class="panel"><h2>訓練圖的度數分布</h2>${histogram}
    <div class="choices" aria-label="查看訓練節點">${["A","B","C"].map(k=>button(k,"inspect",k,state.inspect===k)).join("")}</div>
    <p class="formula">${node.key} · ID ${node.id} · degree ${integer.format(node.trainDegree)}</p>
    <p class="note">無向藥物交互作用圖。資料未提供節點特徵。Official 採 protein-target split。</p></section></div>`;
}
export function metric(data,state) {
  const {k,negative,positive}=data.toys.metric, sorted=[...negative].sort((a,b)=>b-a);
  const cutoff=sorted[k-1], hits=positive.filter(v=>v>cutoff).length, x=v=>29+v*516;
  const show=state.step>=1;
  return `<div class="grid"><section class="panel"><div class="panel-head"><h2>同一組負樣本的分數</h2>${tag("教學示意","toy")}</div>
    <svg viewBox="0 0 575 185" role="img" aria-label="30 個玩具負分和第 20 高門檻">
    <line x1="29" y1="116" x2="545" y2="116" stroke="#8794aa"/>
    ${negative.map(v=>`<circle cx="${x(v)}" cy="105" r="4.5" fill="${show&&v===cutoff?"#b05c00":"#8fa1c2"}"/>`).join("")}
    ${show?`<path d="M${x(cutoff)} 44V119" stroke="#b05c00" stroke-dasharray="5 5"/><text x="${x(cutoff)}" y="30" fill="#764300" text-anchor="middle">第 20 高 · ${cutoff.toFixed(4)}</text>`:""}
    <text x="29" y="145" font-size="13">0</text><text x="545" y="145" font-size="13" text-anchor="end">1</text></svg>
    <p class="note">每個正例和同一池負例比。嚴格高於第 K 高負分便算命中。</p></section>
    <section class="panel"><h2>哪些正樣本命中？</h2><div class="metric-points">
    ${positive.map((v,i)=>`<button type="button" data-action="metric" data-value="${i}" aria-pressed="${state.metric===i}" class="${state.step===2?v>cutoff?"hit":"miss":""} number">${v.toFixed(4)}</button>`).join("")}</div>
    ${state.metric!==null&&show?`<p class="callout">${positive[state.metric]===cutoff?"分數與門檻相同，平手未命中。":positive[state.metric]>cutoff?"分數嚴格高於門檻，命中。":"分數低於門檻，未命中。"}</p>`:""}
    ${state.step===2?`<p class="formula">Hits@20 = ${hits}/${positive.length} = ${100*hits/positive.length}%</p>`:"<p>選一個正分，查看它與第 20 高負分的比較。</p>"}</section></div>`;
}
