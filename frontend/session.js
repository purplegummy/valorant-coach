"use strict";
const $=id=>document.getElementById(id), video=$("player"), chart=$("chart");
const put=(id,s)=>$(id).textContent=s;
const fmt=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const pair=(a,b)=>(a??"—")+" / "+(b??"—");
const node=(tag,text)=>{const n=document.createElement(tag);n.textContent=text;return n;};
let items=[],item,index=0,previous;
const reasons={buy_phase:"Buy phase",spectator:"Spectating a teammate",scoreboard:"Scoreboard open",between:"Between rounds",unclear:"Round HUD unclear",unknown:"Player view unconfirmed"};
function seek(ms){
  video.currentTime=ms/1000;
  video.play().catch(()=>{});
  render();
}
function changeList(r){
  const events=r.events.map(e=>{
    const d=e.evidence;
    const label=d.slot?d.slot+(d.indicator?" · indicator off":" · likely used"):
      ["health","armor"].filter(k=>d[k]).map(k=>k+" "+d[k].join(" → ")).join(" · ")||e.type;
    return {ms:e.ms,label,actor:r.agent};
  });
  // These changes describe the team HUD and do not attribute an elimination.
  let prev;
  for(const p of r.samples){
    if(p.prob==null)continue;
    if(prev&&p.ms-prev.ms<=1500&&p.score.join()===prev.score.join()){
      if(prev.phase==="clock"&&p.phase==="planted")events.push({ms:p.ms,label:"Spike planted",actor:"Round"});
      if(prev.friends!==p.friends||prev.foes!==p.foes){
        const counts=q=>q.friends+"v"+q.foes;
        events.push({ms:p.ms,label:counts(prev)+" → "+counts(p)+" alive",actor:"Team HUD"});
      }
    }
    prev=p;
  }
  return events.sort((a,b)=>a.ms-b.ms);
}
function plot(){
  if(!item||!video.duration)return;
  const w=chart.clientWidth,h=chart.clientHeight;
  chart.width=w*2;chart.height=h*2;
  const c=chart.getContext("2d");c.scale(2,2);
  const x=ms=>ms*w/(video.duration*1000);
  c.fillStyle="#ffffff18";
  for(const y of [0,h/2,h-1])c.fillRect(0,y,w,1);
  for(const t of item.chapters)c.fillRect(x(t.ms),0,1,h);
  c.strokeStyle="#c2f76b";c.lineWidth=2;c.beginPath();
  let prev;
  for(const p of item.samples){
    if(p.prob==null){prev=null;continue;}
    const y=2+(h-4)*(1-p.prob);
    if(prev&&p.ms<=prev.until)c.lineTo(x(p.ms),y);
    else c.moveTo(x(p.ms),y);
    c.lineTo(x(p.until),y);prev=p;
  }
  c.stroke();c.fillStyle="white";c.fillRect(x(video.currentTime*1000),0,1.5,h);
}
function render(){
  if(!item||!video.duration)return;
  const ms=Math.round(video.currentTime*1000);
  put("range",fmt(ms/1000)+" / "+fmt(Math.round(video.duration)));
  plot();
  const mode=item.modes.findLast(m=>m.ms<=ms)?.mode;
  const p=item.samples.findLast(o=>o.ms<=ms&&ms<o.until);
  const chapter=item.chapters.findLastIndex(t=>t.ms<=ms);
  for(const [i,b] of [...$("chapters").children].entries())b.classList.toggle("active",i===chapter+1);
  if(previous===(p||mode))return;
  previous=p||mode;
  const a=p?.prob==null?null:Math.round(p.prob*100);
  put("chance",a==null?"—":a+"%");
  put("attack","Your team "+(a==null?"—":a+"%"));
  put("defense","Opponents "+(a==null?"—":100-a+"%"));
  $("meter").classList.toggle("valid",a!=null);$("fill").style.width=(a??0)+"%";
  put("actor",p?item.agent+" · "+p.side:reasons[mode]||"Waiting for player HUD");
  put("clock",p?.phase==="planted"?"Planted":p?.clock!=null?fmt(p.clock):"");
  put("score",p?.score.join(" / ")??"—");put("alive",pair(p?.friends,p?.foes));put("hp",pair(p?.health,p?.armor));
  $("slots").replaceChildren(...Object.entries(p?.slots??{}).map(([name,b])=>{
    const n=node("span",name+(b==null?" ?":b?" ✓":" · empty"));if(b)n.className="ready";return n;
  }));
  put("why",!p?"The video continues. Estimates resume when your live HUD is confirmed.":a!=null?
    "Round win estimate · your team's perspective.":p.phase==="clock"&&!(p.clock>=15&&p.clock<=100)?
    "Timer unclear or outside the model’s range.":"Confirming the roster and player view.");
}
function select(i){
  index=(i+items.length)%items.length;
  item=items[index];previous=null;$("pick").selectedIndex=index;
  put("title",item.title);put("source",(item.chapters.length?"Full match":"Medal clip")+" · "+item.agent+" · "+(index+1)+" of "+items.length);
  const markers=[{ms:0},...item.chapters];
  $("chapters").replaceChildren(...markers.map((c,k)=>{
    const b=node("button",k?"R"+k:"Start");b.append(node("time",fmt(c.ms/1000)));
    b.onclick=()=>seek(c.ms);return b;
  }));
  const valid=item.samples.filter(s=>s.prob!=null);
  put("coverage",valid.length+" estimates across "+(valid.reduce((n,p)=>n+p.until-p.ms,0)/1000).toFixed(1)+" seconds of player footage.");
  const events=changeList(item);
  $("events").replaceChildren(...events.map(e=>{
    const b=node("button","");b.append(node("time",fmt(e.ms/1000)),node("span",e.label),node("small",e.actor));
    b.onclick=()=>seek(Math.max(0,e.ms-1500));return b;
  }));
  if(!events.length)put("events","No changes confirmed.");
  $("overlay").hidden=true;
  video.onloadedmetadata=()=>seek(item.chapters[0]?.ms??0);
  video.src=item.src;
}
video.onerror=()=>{$("overlay").hidden=false;put("overlay","Could not load this video.");};
$("next").onclick=()=>select(index+1);$("prev").onclick=()=>select(index-1);
$("pick").onchange=e=>select(e.target.selectedIndex);
chart.onclick=e=>{if(video.duration)seek(video.duration*1000*e.offsetX/chart.clientWidth);};
video.onseeked=render;window.onresize=plot;
fetch("/sessions.json").then(r=>r.json()).then(data=>{
  items=data.items;
  $("pick").replaceChildren(...items.map(r=>node("option",r.title)));
  put("status","● On this PC · "+items.length+" recordings");
  put("model","XGBoost · "+data.rounds+" tournament rounds");
  select(0);setInterval(render,100);
}).catch(()=>put("title","Could not load recording list"));
