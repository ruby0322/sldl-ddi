
import {button,escape} from "./graph.js";
import {overview,metric} from "./overview.js";
import {family,familySteps} from "./families.js";
import {reveal} from "./reveal.js";
import {benchmark} from "./benchmark.js";

const scenes = [
  ["dataset","Dataset","ogbl-ddi 的資料與圖結構","從官方切分放大到案例的訓練圖。",3,overview],
  ["metric","Metrics","Hits@20 的門檻","一個正分，要超過整組負分中的第 20 高分。",3,metric],
  ["aa","AA Family","先看共同鄰居","同樣的兩個鄰居，會得到怎樣的排序？",familySteps.aa,family],
  ["node","Node2Vec","用遊走學向量","先學節點表示，再替候選配對打分。",familySteps.node,family],
  ["gnn","GNN Family","從鄰域聚合表示","每層把端點自己的向量與鄰居的訊息合在一起。",familySteps.gnn,family],
  ["reveal","案例揭曉","從二選一回到完整負樣本池","比較模型排序、分歧案例及各自的門檻。",3,reveal],
  ["benchmark","Full Benchmark","完整資料集的測試結果","用同一評估指標比較各模型的表現和 seed 間波動。",3,benchmark],
];
const stage=document.querySelector("#stage"), chapters=document.querySelector("#chapters");
const transport=document.querySelector("#transport");
const scenarios=["official","edges0.5","random"];
const defaults={dataset:"",metric:"",aa:"aa",node:"biased",gnn:"sage",reveal:"",benchmark:""};
const state={scene:"dataset",step:0,playing:false,vote:null,revealed:false,caseId:"shared",
  candidate:"B",mode:"",scenario:"official",k:20,inspect:"A",metric:null,term:null};
let data, timer;
const current=()=>scenes.find(row=>row[0]===state.scene);
const numeric=value=>typeof value==="number"&&Number.isFinite(value);

function validate(bundle) {
  if(bundle.schemaVersion!==1) throw new Error("需要 Demo JSON schema v1");
  if(bundle.dataset.numNodes!==4267||bundle.graph.nodes.length!==6||bundle.graph.trainEdges.length!==7||
      bundle.dataset.degreeBins.reduce((a,b)=>a+b.count,0)!==bundle.dataset.numNodes)
    throw new Error("資料集或六節點圖統計不符");
  const sources=new Set(bundle.provenance.sources.map(row=>row.id));
  if(bundle.quick.methods.length!==3||bundle.quick.methods.some(m=>!numeric(m.threshold20)||
     !sources.has(m.metricsSourceId)||!sources.has(m.scoresSourceId)||
     ["AB","AC","AE"].some(key=>!numeric(bundle.pairs[key].scores[m.method]))))
    throw new Error("案例分數、門檻或來源缺漏");
  const resultKeys=new Set(bundle.benchmark.map(r=>[r.method,r.scenario,r.k].join("/")));
  if(bundle.benchmark.length!==99||resultKeys.size!==99||
     bundle.benchmark.some(r=>![0,5].includes(r.n)||r.sourceIds.length!==r.n||
        r.sourceIds.some(id=>!sources.has(id))||
        (r.n? ![r.meanPct,r.sdPct].every(v=>numeric(v)&&v>=0&&v<=100):r.meanPct!==null||r.sdPct!==null)))
    throw new Error("正式指標格式或來源不符");
}

function stop() {
  clearTimeout(timer);
  state.playing=false;
}
function jump(id,clearVote=false) {
  stop();
  Object.assign(state,{scene:id,step:0,revealed:false,caseId:"shared",candidate:"B",
    mode:defaults[id],scenario:"official",k:20,inspect:"A",metric:null,term:null});
  if(clearVote||id==="dataset"||id==="aa") state.vote=null;
}
function setStep(value) {
  state.step=Math.max(0,Math.min(current()[4]-1,value));
  if(state.scene==="reveal") state.revealed=state.step>=1;
  if(state.scene==="benchmark") state.scenario=scenarios[state.step];
  if(state.step===current()[4]-1) stop();
}
function render() {
  const [,label,title,description,count,view]=current();
  const focused=document.activeElement;
  const active=focused?.dataset.action ? [focused.dataset.action,focused.dataset.value] : [];
  chapters.innerHTML=scenes.map(([id,caption])=>`<button type="button" data-action="scene" data-value="${id}"${id===state.scene?' aria-current="step"':""}>${caption}</button>`).join("");
  stage.innerHTML=`<header class="heading"><div><h1>${title}</h1><p>${description}</p></div></header>
    <div class="enter" aria-label="${label}">${view(data,state)}</div>`;
  stage.setAttribute("aria-busy","false");
  transport.hidden=false;
  transport.innerHTML=`<div class="choices">
    ${button("重置","reset","")}${state.step?button("← 上一步","step",state.step-1):'<button disabled>← 上一步</button>'}
    <button type="button" data-action="play" data-value="" class="primary">${state.playing?"暫停":state.step===count-1?"重播":"播放"}</button>
    ${state.step<count-1?button("下一步 →","step",state.step+1):button("下一章 →","next","")}
    </div><span class="progress" role="status">${label} · ${state.step+1}/${count}　<span class="note">← → 步進 · 空白播放 · R 重置</span></span>`;
  if(active.length) {
    const match=[...document.querySelectorAll("[data-action]")].find(e=>e.dataset.action===active[0]&&e.dataset.value===active[1]);
    (match??document.querySelector('[aria-current="step"]'))?.focus({preventScroll:true});
  }
}
function schedule() {
  clearTimeout(timer);
  if(!state.playing) return;
  timer=setTimeout(()=>{
    setStep(state.step+1);
    render();
    schedule();
  },2200);
}
function action(name,value) {
  if(name==="play") {
    if(state.playing) stop();
    else {
      if(state.step===current()[4]-1) setStep(0);
      state.playing=true;
    }
    render();
    schedule();
    return;
  }
  stop();
  switch(name) {
    case "scene": jump(value); break;
    case "reset": jump(state.scene); break;
    case "step": setStep(Number(value)); break;
    case "next": {
      const index=scenes.findIndex(row=>row[0]===state.scene);
      jump(scenes[(index+1)%scenes.length][0]);
      break;
    }
    case "inspect": state.inspect=value; break;
    case "metric": state.metric=Number(value); if(state.step===0) setStep(1); break;
    case "candidate": state.candidate=value; state.term=null; break;
    case "vote": state.vote=value; break;
    case "term": state.term=Number(value)||null; break;
    case "mode": state.mode=value; break;
    case "case": state.caseId=value; break;
    case "scenario": setStep(scenarios.indexOf(value)); break;
    case "k": state.k=Number(value); break;
  }
  render();
}

async function start() {
  try {
    const response=await fetch("./assets/demo.v1.json");
    if(!response.ok) throw new Error("展示資料載入失敗 (HTTP "+response.status+")");
    data=await response.json();
    validate(data);
    document.addEventListener("click",event=>{
      const target=event.target.closest("[data-action]");
      if(target&&!target.disabled) action(target.dataset.action,target.dataset.value);
    });
    document.addEventListener("keydown",event=>{
      if(event.altKey||event.ctrlKey||event.metaKey) return;
      if(event.target.matches("g[role=button]")&&["Enter"," "].includes(event.key)) {
        event.preventDefault();
        action("inspect",event.target.dataset.value);
        return;
      }
      if(event.key===" "&&event.target.closest("button,a,summary,input")) return;
      const shortcut={"ArrowLeft":["step",state.step-1],"ArrowRight":["step",state.step+1],
        " ":["play",""],"r":["reset",""],"Home":["scene","dataset"]}[event.key];
      if(shortcut) {event.preventDefault();action(...shortcut);}
    });
    render();
  } catch(error) {
    stage.setAttribute("aria-busy","false");
    stage.innerHTML=`<section class="panel" role="alert"><h1>展示資料無法開啟</h1><p>${escape(error.message)}</p>
      <p>使用 localhost 開啟 Demo，並確認 assets/demo.v1.json 和網頁位於同一份 web/。備援可使用原 Notebook 的圖與已保存的正式結果。</p></section>`;
  }
}
start();
