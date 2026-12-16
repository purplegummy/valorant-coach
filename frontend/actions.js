"use strict";
const $ = id=>document.getElementById(id);
const put=(id,text)=>{$(id).textContent=text};
const video=$("replay"), slider=$("scrub"), model=$("model");
let perspective="attack";
const sideName=side=>side==="attack"?"Attack":"Defense";
const onAttack=p=>p.side?p.side==="attack":Boolean(p.attacking??p.features?.attacking);
const followsCamera=p=>onAttack(p)===(perspective==="attack");
function chance(p,side=perspective){
  // Round once. Both sides, the plot and all deltas share that one integer.
  const pov=Math.round(p[model.value]*100);
  return onAttack(p)===(side==="attack")?pov:100-pov;
}
const aliveLabel=(attack,defense)=>"Attack "+attack+" · Defense "+defense;
function rosterLabel(p){
  const {total_alive:n,alive_advantage:d}=p.features;
  const diff=onAttack(p)?d:-d;
  return aliveLabel((n+diff)/2,(n-diff)/2);
}
const clock=s=>(s>=3600?Math.floor(s/3600)+":":"")+[Math.floor(s/60)%60,Math.floor(s%60)].map(n=>String(n).padStart(2,"0")).join(":");
const label=s=>s.startsWith("utility_")?s.slice(8)+" ability available":s.replaceAll("_"," ");
let index=0,items=[],report,item,duration;
const at=ms=>(ms-item.start_ms)/1000;
const same=(a,b)=>a && b && a.segment===b.segment && a.agent===b.agent && onAttack(a)===onAttack(b) && b.ms<=a.until;
const names={recent_ability_use:"Recent ability use",estimated_nearest_teammate_distance:"Estimated teammate distance",estimated_team_spread:"Estimated team spread",alive_advantage:"Player advantage",total_alive:"Players alive",planted:"Spike planted",
  displacement_per_s:"Movement rate",since_death_ms:"Time since public elimination",recent_advantage:"Recent feed advantage",clock_seconds:"Round clock",team_spread:"Team spread",
  nearest_teammate_distance:"Nearest teammate distance",displacement:"Movement",movement_ms:"Movement coverage",
  ready_abilities:"Ready abilities",unresolved_teammates:"Unlocated teammates",max_nearest_friendly:"Largest teammate gap",
  occupied_friendly_areas:"Areas occupied",pov_nearest_site:"Distance to nearest site",since_damage_ms:"Time since damage"};
function format(v){
  return v==null?"unknown":String(Math.round(v*1000)/1000);
}
function reason(a,b){
  const k=model.value, before=a.terms[k], after=b.terms[k];
  const keys=Object.keys(after).filter(x=>x!=="bias" && Math.abs(after[x]-before[x])>1e-6)
    .sort((x,y)=>Math.abs(after[y]-before[y])-Math.abs(after[x]-before[x]));
  return keys.slice(0,2).map(key=>{
    const direction=followsCamera(b)?1:-1;
    const relative=key==="alive_advantage"||key==="recent_advantage";
    const value=p=>relative && p.features[key]!=null?direction*p.features[key]:p.features[key];
    const u=value(a), v=value(b);
    const title=((after[key]-before[key])*direction>0?"↑ ":"↓ ")+(names[key]??label(key));
    if(u===v)return title+" (interaction)";
    if(key==="clock_seconds" && b.features.planted)return title+" replaced by spike indicator";
    if(v==null)return title+" now unavailable";
    if(u==null)return title+" now readable ("+format(v)+")";
    return title+" "+format(u)+" → "+format(v);
  }).join(" · ");
}
function entry(id,ms,heading,detail,delta){
  const button=document.createElement("button");
  button.type="button";button.dataset.ms=ms;
  const add=(tag,value)=>{const el=document.createElement(tag);el.textContent=value;button.append(el);return el;};
  add("time",at(ms).toFixed(1)+"s");add("span",heading);
  if(delta!=null)add("b",(delta>0?"+":"")+delta+" pp").classList.toggle("drop",delta<0);
  add("small",detail);
  button.onclick=()=>{video.pause();video.currentTime=at(ms)+.01;render();if(grip.hidden)viewer.scrollIntoView({block:"nearest"});};
  $(id).append(button);
}
function eventText(e){
  const x=e.evidence;
  if(e.type==="death")return "Died to "+x.killer;
  if(e.type==="public_elimination")return x.killer+" eliminated "+x.victim;
  if(x.victim)return "Eliminated "+x.victim;
  if(x.killer)return "Eliminated by "+x.killer;
  if(x.ammo)return "Firing burst · "+x.ammo.join(" → ");
  if(x.indicator)return x.slot+" indicator went dark · use uncertain";
  if(x.slot)return "Likely used "+x.slot+(x.charges[1]>0?" · another charge left":"");
  if(x.possible_teammates)return "Possible trade for "+x.possible_teammates.join(" or ");
  if(x.zone)return (e.type==="zone_entry"?"Entered ":"Left ")+x.zone;
  if(x.teammate)return "Possible trade for "+x.teammate;
  if(x.health||x.armor)return ["health","armor"].filter(k=>x[k]).map(k=>k+" "+x[k].join(" → ")).join(" · ");
  return label(e.type);
}
function draw(){
  const k=model.value;
  const side=sideName(perspective),color=perspective==="attack"?"#c2f76b":"#c4b0ff";
  put("chanceTitle",side+" win chance");
  put("chartTitle",side+" win chance");
  put("changesTitle","Changes in "+perspective+" win chance");
  $("chance").style.color=color;
  for(const id of ["attack","defense"])$(id).setAttribute("aria-pressed",String(id===perspective));
  const x=ms=>Math.round(at(ms)*1000/duration);
  $("changes").replaceChildren();$("events").replaceChildren();$("technical").replaceChildren();$("quality").open=false;
  let svg=[4,54,104].map(y=>'<path stroke="#373c42" d="M0 '+y+'H1000"/>').join("");
  item.points.forEach((p,i)=>{
    const a=item.points[i-1],next=item.points[i+1],start=x(p.ms),y=104-chance(p);
    const stop=Math.min(p.until,next?.ms??item.end_ms);
    const end=next&&!same(p,next)?Math.max(start,x(stop)-3):x(stop);
    svg+='<path fill="'+color+'18" stroke="none" d="M'+start+' 104V'+y+'H'+end+'V104Z"/>';
    svg+='<path stroke="'+color+'" stroke-width="3" d="M'+start+" "+y+"H"+end+'"/>';
    if(!same(a,p))return;
    svg+='<path stroke="'+color+'" d="M'+start+" "+(104-chance(a))+"V"+y+'"/>';
    const delta=chance(p)-chance(a);
    if(delta){
      const summary=reason(a,p);
      const quality=summary.includes("now unavailable")||summary.includes("now readable");
      entry(quality?"technical":"changes",p.ms,side+" · "+chance(a)+"% → "+chance(p)+"%",p.agent+" ("+(onAttack(p)?"attack":"defense")+") · "+summary,delta);
    }
  });
  for(const e of item.events){
    const last=item.unscored?.find(o=>o.ms===e.ms);
    entry("events",last?e.ms:e.evidence.first_seen_ms??e.ms,eventText(e),last?(e.player??"Round")+" · "+aliveLabel(0,1+last.teammates_alive)+" · defuse still needed":e.player??"Public round event");
    svg+='<path stroke="#f9bc73" stroke-width="4" d="M'+x(e.ms)+' 94V108"/>';
  }
  for(const o of item.unscored??[]){
    svg+='<rect x="'+x(o.ms)+'" y="4" width="'+Math.max(1,x(Math.min(o.ms+240,item.end_ms))-x(o.ms))+'" height="100" fill="#f9bc7326"/>';
  }
  if(!$("events").childElementCount)put("events","No confirmed events in this excerpt.");
  const n=$("technical").childElementCount;
  $("quality").hidden=!n;
  put("qualityTitle","Reading changes ("+n+")");
  if(!$("changes").childElementCount)put("changes","No clear whole-point change within a continuous view.");
  $("chart").innerHTML=svg+'<path id="cursor" stroke="white" d="M0 0V108"/>';
  $("ticks").replaceChildren(...[0,.25,.5,.75,1].map(f=>{const e=document.createElement("span");e.textContent=(duration*f).toFixed(1)+"s";return e;}));
  const family=k==="basic"?"xgboost":k;
  const scores=report.by_state??{};
  const summaries=[["five_v_five","5v5"],["uneven","Uneven teams"],["preplant","Before plant"],["planted","After plant"]]
    .filter(([key])=>scores[key])
    .map(([key,label])=>label+" "+scores[key].brier[k].toFixed(3)+" ("+scores[key].rounds+" rounds)");
  const overall=k==="basic"?report.basic_brier[family]:report.brier[family];
  put("povMetrics","Tournament holdout Brier score · "+overall.toFixed(3)+" selected · "+report.brier.xgboost.toFixed(3)+" full XGBoost · "+report.basic_brier.xgboost.toFixed(3)+" basic XGBoost · 0.250 at a constant 50%. Lower is better. "+
    (summaries.length?summaries.join(" · ")+". Groups can overlap.":""));
  render();
}
function render(){
  if(!item)return;
  const t=Math.min(video.currentTime,duration-.001),ms=item.start_ms+1000*t;
  const sample=item.points.findLast(q=>q.ms<=ms && ms<q.until);
  const unscored=item.unscored?.findLast(o=>o.ms<=ms && ms-o.ms<420 && (!sample || sample.ms<=o.ms));
  const p=unscored?null:sample;
  const f=p?.features;
  const gap=!p&&!unscored?item.gaps?.find(g=>g.ms<=ms && ms<g.until)?.reason:null;
  const partial=!p&&!unscored&&item.partial?.findLast(o=>o.ms<=ms && ms-o.ms<320);
  const view=p?.observation??unscored??partial;
  showData(p,ms,unscored||partial);
  const ready=view?.availability??{};
  const skills=$("skills");
  if(skills)skills.replaceChildren(...Object.entries(ready).map(([name,v])=>{
    const el=document.createElement("span"),lit=view.indicators?.[name];
    el.textContent=name+" · "+(v==null?(lit==null?"?":lit?"lit":"dim"):v?"ready":"spent");
    el.title=v==null?"Exact availability unknown":"Two matching HUD readings";
    el.className=v==null?"unknown":v?"ready":"spent";
    return el;
  }));
  slider.value=t;
  if(!dragSeek) timeline.value=t;
  put("elapsed",t.toFixed(1)+" / "+duration.toFixed(1));
  put("time",t.toFixed(1)+" / "+duration.toFixed(1)+"s");
  $("cursor").setAttribute("transform","translate("+1000*t/duration+",0)");
  put("chance",p?chance(p)+"%":"—");
  put("attackPct",p?chance(p,"attack")+"%":"—");
  put("defensePct",p?chance(p,"defense")+"%":"—");
  $("fill").style.width=p?chance(p,"attack")+"%":"0";
  $("fill").parentElement.classList.toggle("unknown",!p);
  put("actor",p?p.agent+" · "+(onAttack(p)?"Attack":"Defense"):"Awaiting a clear POV");
  put("phase",p?f.planted?"Planted":clock(f.clock_seconds):"—");
  put("hp",f?.health??"—");
  put("alive","Alive · "+(p?rosterLabel(p):aliveLabel("—","—")));
  put("status",p?model.value==="basic"?"Inputs are side, player advantage and plant status.":(f.nearest_teammate_distance!=null?"Teammate spacing observed.":f.estimated_nearest_teammate_distance!=null?"Teammate spacing estimated.":"Teammate spacing unknown."):"No reliable estimate at this timestamp.");
  for(const button of document.querySelectorAll(".audit button"))button.classList.toggle("current",ms>=+button.dataset.ms&&ms-Number(button.dataset.ms)<480);
  const latest=item.events.findLast(e=>ms>=e.ms&&ms-e.ms<1300);
  const eventStatus=latest?(latest.player??"Round")+" · "+eventText(latest):"";
  if(gap || latest)put("status",[eventStatus,gap].filter(Boolean).join(" · "));
  if(partial){
    put("actor",partial.agent+" · "+(partial.side==="attack"?"Attack":"Defense"));
    put("phase",partial.phase==="planted"?"Planted":partial.clock_seconds==null?"—":clock(partial.clock_seconds));
    put("hp",partial.health??"—");
    if(partial.teammates_alive!=null&&partial.enemies_alive!=null){
      const us=partial.teammates_alive+1,them=partial.enemies_alive;
      put("alive","Alive · "+(partial.side==="attack"?aliveLabel(us,them):aliveLabel(them,us)));
    }
  }
  if(unscored){
    put("actor",unscored.agent+" · Defense");
    put("phase",unscored.personal_interaction==="defuse"?"Defusing":"Planted");
    put("hp",unscored.health??"—");
    put("alive","Alive · "+aliveLabel(0,1+unscored.teammates_alive));
    put("status","Last attacker eliminated. "+(unscored.personal_interaction==="defuse"?"Defuse underway. ":"Defuse still needed. ")+"No trained estimate for this state.");
  }
}
function showData(p,ms,unscored){
  const panel=$("inspector");
  put("sampleTime",p?at(p.ms).toFixed(3)+" s · "+p.side+" "+p.agent:"No estimate");
  if(!panel.open)return;
  const dump=v=>JSON.stringify(v,(_,x)=>typeof x==="number"?Number(x.toFixed(5)):x,2);
  const event=item.events.findLast(e=>ms>=(e.evidence.first_seen_ms??e.ms)&&ms<e.ms+600);
  const observation=p?.observation??unscored;
  put("observed",observation?dump(observation):event?dump(event):"No supported POV sample at this time.");
  const inputs=p?Object.fromEntries(Object.keys(p.terms[model.value]).filter(k=>k!=="bias").map(k=>[k,p.features[k]??null])):null;
  put("features",p?dump(inputs):"No estimate at this time.");
}
$("inspector").ontoggle=render;
$("download").onclick=()=>{
  const points=item.points;
  const payload={rounds:report.rounds,...(report.player_pov?{external_source:item.source}:{held_out:item.source}),origin:"heuristic",...item,points};
  const link=document.createElement("a");
  link.download=item.source+"-"+item.map+"-"+item.number+"-"+report.rounds+".json";
  link.href=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)],{type:"application/json"}));
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
function select(i,keepVideo=false){
  index=(i+items.length)%items.length;
  item=items[index];$("round").value=index;
  duration=at(item.end_ms);slider.max=timeline.max=duration;
  put("event",item.source+" · "+clock(item.start_ms/1000)+" · "+item.tournament);
  put("title",item.map+" · Round "+item.number);
  const fold=report.folds.find(f=>f.held_out===item.source);
  put("training",report.player_pov
    ?report.rounds+" tournament training rounds · Local footage excluded from training · Side and round checked manually"
    :fold.train_rounds+" training rounds · Replay broadcast excluded · "+report.rounds+" total rounds across "+report.sources.length+" broadcasts");
  const context=$("sourceContext");
  if(context && report.continued && !report.player_pov)context.textContent="Full XGBoost has continued training. Basic XGBoost and logistic regression are fixed reference models. Each prediction excludes its own broadcast.";
  if(context && report.player_pov)context.textContent="Local clip · Ability events come from visible charge changes. Estimates use the tournament model and may be less accurate on personal recordings. Scores above were measured on tournaments. Replay overlays are excluded from prediction.";
  if(!keepVideo)video.src=item.src;
  draw();
  document.dispatchEvent(new Event("roundchange"));
  if(!keepVideo && !$("activity").open)video.play().catch(()=>{});
}
const viewer=$("viewer"),timeline=$("timeline"),grip=$("grip");
let dragSeek=false, resume=false, drag=null;
function toggle(){if(video.paused)video.play().catch(()=>{});else video.pause();}
function playState(){
  put("play",video.paused?"▶":"Ⅱ");
  $("play").setAttribute("aria-label",video.paused?"Play":"Pause");
}
video.controls=false;
$("bar").hidden=false;
video.onclick=$("play").onclick=toggle;
for(const type of ["play","pause","ended"])video.addEventListener(type,playState);
for(const input of [timeline,slider]){
  input.onpointerdown=e=>{
    dragSeek=true;resume=!video.paused;
    input.setPointerCapture(e.pointerId);video.pause();
  };
  input.oninput=()=>{
    if(item && video.readyState){video.currentTime=Number(input.value);render();}
  };
  input.onlostpointercapture=()=>{
    dragSeek=false;
    if(resume)video.play().catch(()=>{});
    resume=false;render();
  };
}
function floating(on){
  viewer.classList.toggle("floating",on);
  grip.hidden=!on;
  $("float").setAttribute("aria-pressed",String(on));
  $("float").title=on?"Dock video":"Float video";
  $("float").setAttribute("aria-label",$("float").title);
  viewer.style.left=viewer.style.top="";
}
$("float").onclick=()=>floating(grip.hidden);
function move(x,y){
  viewer.style.left=Math.max(0,Math.min(innerWidth-viewer.offsetWidth,x))+"px";
  viewer.style.top=Math.max(0,Math.min(innerHeight-viewer.offsetHeight,y))+"px";
}
grip.onpointerdown=e=>{
  const rect=viewer.getBoundingClientRect();
  drag=[e.clientX-rect.left,e.clientY-rect.top];grip.setPointerCapture(e.pointerId);
};
grip.onpointermove=e=>{if(drag)move(e.clientX-drag[0],e.clientY-drag[1]);};
grip.onlostpointercapture=()=>{drag=null;};
window.addEventListener("resize",()=>{if(!grip.hidden)move(viewer.offsetLeft,viewer.offsetTop);});
function expanded(){
  const on=!!document.fullscreenElement||viewer.classList.contains("expanded");
  $("float").hidden=on;
  $("expand").title=on?"Exit fullscreen":"Fullscreen (F)";
  $("expand").setAttribute("aria-label",on?"Exit fullscreen":"Fullscreen");
  $("expand").setAttribute("aria-pressed",String(on));
}
async function fullscreen(){
  if(document.fullscreenElement){await document.exitFullscreen();return;}
  if(viewer.classList.contains("expanded"))viewer.classList.remove("expanded");
  else{
    floating(false);
    try{await viewer.requestFullscreen();}
    catch{viewer.classList.add("expanded");}
  }
  expanded();
}
document.addEventListener("fullscreenchange",expanded);
$("expand").onclick=video.ondblclick=fullscreen;
$("back").onclick=()=>select(index-1);
$("forward").onclick=()=>select(index+1);
$("round").onchange=e=>select(Number(e.target.value));
model.onchange=()=>{if(item)draw();};
for(const id of ["attack","defense"])$(id).onclick=()=>{
  if(perspective===id)return;
  perspective=id;
  if(item)draw();
};
for(const name of ["timeupdate","seeked","loadedmetadata","pause"])video.addEventListener(name,render);
video.onerror=()=>put("status","Could not decode the local excerpt.");
document.addEventListener("keydown",e=>{
  if(e.target.matches("textarea"))return;
  if(e.key==="Escape"&&(viewer.classList.contains("expanded")||document.fullscreenElement)){fullscreen();return;}
  if(e.key==="Escape"&&!grip.hidden){floating(false);return;}
  if(!item||e.target.matches("select"))return;
  if(e.code==="KeyF"&&!e.ctrlKey&&!e.metaKey&&!e.altKey){fullscreen();return;}
  if(e.target.matches("input"))return;
  if(e.target.matches("button,video,summary"))return;
  if(e.key==="ArrowRight")select(index+1);
  if(e.key==="ArrowLeft")select(index-1);
  if(e.code==="Space"){e.preventDefault();if(video.paused)video.play();else video.pause();}
});
const checkpoint=$("checkpoint");
let checkpoints=[];
const revision=r=>r.revision??String(r.rounds);
const sameExcerpt=(a,b)=>a.source===b.source && a.start_ms===b.start_ms && a.end_ms===b.end_ms;
function switchCheckpoint(){
  const current=item??checkpoints[0].items.find(i=>[i.source,i.map,i.number].join("-")===new URLSearchParams(location.search).get("round"));
  ({items,report}=checkpoints[Number(checkpoint.value)]);
  const pos=current?items.findIndex(i=>sameExcerpt(i,current)):-1;
  $("round").replaceChildren(...items.map((it,i)=>new Option(it.map+" · R"+it.number+" · "+it.source,i)));
  select(Math.max(pos,0),Boolean(item)&&pos>=0);
}
checkpoint.onchange=switchCheckpoint;
let playlistTag, refreshing=false;
async function progress(){
  const panel=$("pipeline");
  try{
    const response=await fetch("/progress.json",{cache:"no-store"});
    if(response.status===204 || response.status===404){
      panel.hidden=true;
      return;
    }
    if(!response.ok)throw Error();
    const data=await response.json();
    const time=new Date(data.updated);
    put("workerStage",data.stage||"Waiting for worker");
    const rounds=Number.isInteger(data.rounds)?" · "+data.rounds+" rounds live":"";
    const status=(data.error?"Needs attention · ":"")+(data.stage||"Pipeline")+rounds;
    if($("pipelineStage").textContent!==status)put("pipelineStage",status);
    put("pipelineTime",Number.isFinite(time.getTime())?"Updated "+time.toLocaleTimeString([],{hour:"2-digit",minute:"2-digit"}):"");
    $("pipelineTime").title=Number.isFinite(time.getTime())?time.toLocaleString():"";
    panel.classList.toggle("warning",Boolean(data.error));
    $("pipelineError").hidden=!data.error;
    put("pipelineError",data.error??"");
    const list=document.createDocumentFragment();
    for(const [key,value] of Object.entries(data.sources??{})){
      const term=document.createElement("dt"),detail=document.createElement("dd");
      term.textContent=key;detail.textContent=value;list.append(term,detail);
    }
    $("pipelineSources").replaceChildren(list);
    panel.hidden=false;
  }catch{
    if(!panel.hidden)put("pipelineTime","Update unavailable · retrying");
  }
}
async function refresh(){
  if(refreshing || document.hidden)return;
  refreshing=true;
  const status=progress();
  try{
    const headers=playlistTag?{"If-None-Match":playlistTag}:{};
    const response=await fetch("/playlist.json",{cache:"no-store",headers});
    if(response.status===304){
      if(item)$("notice").hidden=true;
      return;
    }
    if(response.status===204){
      if(!item)put("notice","Waiting for the first local checkpoint. This page updates automatically.");
      return;
    }
    if(!response.ok)throw Error("Local predictions unavailable.");
    const data=await response.json();
    if(report && revision(checkpoints[0].report)===revision(data.report)){
      playlistTag=response.headers.get("ETag");
      $("notice").hidden=true;
      return;
    }
    const revisions=[data,...(data.history??[])];
    if(revisions.some(r=>!r.items.length||r.items.some(i=>!/^\/media\/[\w-]+\.mp4$/.test(i.src))))throw Error("Invalid local clip list.");
    // Keep a chosen historical checkpoint or an excerpt absent from the new queue.
    const pinned=item && (checkpoint.selectedIndex>0 || !data.items.some(i=>sameExcerpt(i,item)));
    let selected=0;
    if(pinned){
      selected=revisions.findIndex(r=>revision(r.report)===revision(report) ||
        (!report.revision && r.report.rounds===report.rounds && r.report.reader===report.reader));
      if(selected<0)selected=revisions.push({items,report})-1;
    }
    checkpoints=revisions;
    const counts=new Map();
    checkpoint.replaceChildren(...revisions.map((r,i)=>{
      const n=r.report.rounds, sub=(counts.get(n)??0)+1;
      counts.set(n,sub);
      const suffix=!i?" · latest":r.report.old_hud?" · old HUD":"";
      const expanded=r.report.continued?" · "+r.report.examples+" obs":"";
      const version=sub>1?" · earlier "+(sub-1):"";
      return new Option(n+" rounds"+expanded+suffix+version,i);
    }));
    checkpoint.selectedIndex=selected;
    document.dispatchEvent(new Event("checkpoints"));
    const firstLoad=!item;
    const params=new URLSearchParams(location.search);
    if(firstLoad && data.report.player_pov)model.value="xgboost";
    if(firstLoad && [...model.options].some(o=>o.value===params.get("model"))){
      model.value=params.get("model");
    }
    if(!pinned)switchCheckpoint();
    playlistTag=response.headers.get("ETag");
    if(firstLoad && params.has("t")){
      const t=Number(params.get("t"));
      if(Number.isFinite(t)&&t>=0&&t<duration){
        video.pause();video.currentTime=t;$("inspector").open=true;render();
      }
    }
    $("notice").hidden=true;$("board").hidden=false;
  }catch(e){
    if(!item){$("notice").hidden=false;put("notice",e.message+" Retrying automatically.");}
  }finally{
    await status;
    refreshing=false;
  }
}
document.addEventListener("DOMContentLoaded",refresh,{once:true});
setInterval(refresh,12000);
document.addEventListener("visibilitychange",refresh);
