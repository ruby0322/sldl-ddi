
const layout = {A:[293,177],B:[293,100],C:[293,272],X:[95,177],Y:[491,177],D:[293,38]};
const candidateCurves = {B:"M282 158 Q231 139 282 117", C:"M282 197 Q231 227 282 253"};
export function graph(data, {candidate, selected=[], paths=[], inspect=false, walker=[]}={}) {
  const pathKeys = paths.map(([a,b]) => [a,b].sort().join(""));
  const nodeMarkup = data.graph.nodes.map(({key,id}) => {
    const [x,y] = layout[key];
    const action = inspect ? 'role="button" tabindex="0" data-action="inspect" data-value="'+key+'" aria-label="查看節點 '+key+'"' : "";
    return `<g class="node ${selected.includes(key) ? "selected" : ""}" ${action} transform="translate(${x} ${y})">
      <circle r="23"/><text text-anchor="middle" y="-1" font-size="15">${key}</text>
      <text text-anchor="middle" y="13" font-size="10">${id}</text></g>`;
  }).join("");
  return `<svg class="graph" viewBox="0 0 586 309" ${inspect ? 'role="group"' : 'role="img"'} aria-label="六個節點與七條官方訓練邊">
    ${data.graph.trainEdges.map(([a,b]) => {
      const [x1,y1]=layout[a], [x2,y2]=layout[b];
      return `<line class="edge ${pathKeys.includes([a,b].sort().join("")) ? "active-edge" : ""}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"/>`;
    }).join("")}
    ${candidate ? Object.entries(candidateCurves).map(([key,d]) => `<path class="candidate" d="${d}"/><text x="246" y="${key==="B"?139:227}" font-size="13" fill="#526179">?</text>`).join("") : ""}
    ${nodeMarkup}
    ${walker.length ? `<circle class="walk-marker" aria-hidden="true" r="7" fill="#a35b00" stroke="white" stroke-width="2">
      <animateMotion dur="2s" repeatCount="indefinite" path="${walker.map((key,i)=>`${i?"L":"M"}${layout[key].join(" ")}`).join(" ")}"/>
    </circle>` : ""}</svg><div class="legend"><span>━ 官方訓練邊</span>${candidate ? "<span>┄ 候選配對</span>" : ""}<span>6 節點 · 7 條邊</span></div>`;
}
export const button = (label, action, value, pressed) => `<button type="button" data-action="${action}" data-value="${value}"${pressed===undefined?"":` aria-pressed="${pressed}"`}>${label}</button>`;
export const tag = (label, type) => `<span class="tag ${type}">${label}</span>`;
export const escape = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
