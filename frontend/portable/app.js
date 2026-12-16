"use strict";
const el=id=>document.getElementById(id);
const put=(id,value)=>{el(id).textContent=value;};
const fmt=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
const player=el("player"),agent=el("agent"),side=el("side"),reader=makeReader(DATA);
let url=null,session=0,active=null,job=null,local=false,lastPoint;
const txt=(name,text)=>{const n=document.createElement(name);n.textContent=text;return n;};
const attack=p=>p.side==="attack"?p.prob:1-p.prob;
function message(s){put("message",s);el("message").hidden=!s;}
function render(){
  if(!active)return;
  const {points,start,end}=active;
  const t=player.currentTime,ms=Math.round(t*1000);
  const pos=Math.max(0,Math.min(1,(t-start)/(end-start)));
  el("cursor").style.left=pos*100+"%";
  el("scrub").value=t;
  put("time",fmt(t)+" / "+fmt(end));
  const p=points.findLast(q=>q.ms<=ms&&ms<q.until);
  if(lastPoint===p)return;
  lastPoint=p;
  const a=p?.prob!=null?Math.round(100*attack(p)):null;
  put("chance",a==null?"—":a+"%");
  put("attack",a==null?"—":a+"%");
  put("defense",a==null?"—":100-a+"%");
  el("fill").parentNode.classList.toggle("valid",a!=null);
  el("fill").style.width=(a??0)+"%";
  put("actor",p?p.agent+" · "+p.side:local&&!active.scanned?"Select a clip interval":"HUD unclear");
  put("phase",p?.phase==="planted"?"Planted":p?.clock!=null?fmt(p.clock):"");
  const counts=[p?.friends??"—",p?.foes??"—"];
  put("alive",(p?.side==="defense"?counts.reverse():counts).join(" / "));
  put("hp",(p?.health??"—")+" / "+(p?.armor??"—"));
  const slots=Object.entries(p?.slots??{}).map(([name,ready])=>{
    const n=txt("span",name+(ready==null?" ?":ready?" ✓":" · empty"));
    if(ready)n.className="ready";
    return n;
  });
  el("slots").replaceChildren(...slots);
}
function draw(result,start,end,scanned=true){
  active={...result,start,end,scanned};
  lastPoint=false;
  el("scrub").min=start;el("scrub").max=end;
  const x=ms=>Math.min(1000,Math.max(0,(ms/1000-start)*1000/(end-start)));
  let path="",prev=null,seconds=0;
  for(const p of result.points){
    if(p.prob==null)continue;
    const y=(1-attack(p))*100;
    const join=prev&&p.ms<=prev.until&&prev.side===p.side&&prev.agent===p.agent;
    path+=(join?"L":"M")+x(p.ms)+","+y+"H"+x(p.until);
    seconds+=Math.max(0,Math.min(end*1000,p.until)-Math.max(p.ms,prev?.until??0))/1000;
    prev=p;
  }
  const line=document.createElementNS("http://www.w3.org/2000/svg","path");
  line.setAttribute("d",path);line.setAttribute("vector-effect","non-scaling-stroke");
  el("chart").replaceChildren(line);
  put("range",fmt(start)+" — "+fmt(end));
  put("coverage",scanned?seconds.toFixed(1)+" s with estimates":"Waiting for analysis");
  const buttons=result.events.map(e=>{
    const btn=document.createElement("button");
    btn.append(txt("time",(e.ms/1000).toFixed(1)+"s"),txt("span",e.label),txt("small",e.actor));
    btn.onclick=()=>{player.pause();player.currentTime=e.ms/1000;render();};
    return btn;
  });
  el("events").replaceChildren(...buttons);
  if(!buttons.length)el("events").append(txt("p",scanned?"No changes confirmed in this interval.":"Analyze the selected interval to see changes."));
  render();
}
function cancel(){
  job?.abort();job=null;
  el("progress").hidden=true;put("analyze","Analyze clip");
  for(const input of [agent,side,el("start"),el("end")])input.disabled=false;
}
function openVideo(file,demo=null){
  cancel();message("");session++;
  local=!demo;active=null;
  el("setup").hidden=!local;
  el("analyze").disabled=true;
  for(const [i,b] of [...el("examples").children].entries())b.setAttribute("aria-pressed",String(DATA.examples[i]===demo));
  put("title",demo?demo.title:file.name);
  put("source",demo?demo.subtitle+" · Example":"Personal clip · Local analysis");
  put("explain",demo?"This example uses saved tournament readings and a model evaluated with this broadcast held out. The chart follows Attack across camera switches.":"This clip is analyzed on your device. The chart always follows Attack, even when you play Defense. Ally and opponent counts come from the team portraits. Ability use is inferred from a sustained charge drop.");
  player.pause();
  if(url)URL.revokeObjectURL(url);
  url=URL.createObjectURL(file);
  draw({points:[],events:[]},0,1,false);
  player.onerror=()=>{message("This browser couldn’t play that file. Try an H.264 MP4 in Chrome or Edge.");el("analyze").disabled=true;};
  player.onloadedmetadata=()=>{
    const len=player.duration;
    if(!Number.isFinite(len)||len<.4){message("Use a video with a known duration of at least half a second.");return;}
    if(demo){
      draw(demo,0,len);
      if(demo.points.length){player.currentTime=demo.points[0].ms/1000;render();}
      return;
    }
    el("start").value=0;el("end").value=Math.min(90,len).toFixed(2);
    draw({points:[],events:[]},0,Math.min(90,len),false);
    if(Math.abs(player.videoWidth/player.videoHeight-16/9)>.04 || player.videoHeight<720){
      message("Use an uncropped 16:9 clip at 720p or higher so the HUD lines up.");return;
    }
    el("analyze").disabled=false;
    if(len>90)message("Choose one round. The first 90 seconds are selected.");
  };
  player.src=url;player.load();
}
function example(d){
  const bytes=Uint8Array.from(atob(d.video),c=>c.charCodeAt(0));
  openVideo(new Blob([bytes],{type:"video/mp4"}),d);
}
function waitFor(video,event,signal){
  return new Promise((resolve,reject)=>{
    const timer=setTimeout(fail,15000);
    function cleanup(){
      clearTimeout(timer);video.removeEventListener(event,ok);
      video.removeEventListener("error",fail);signal.removeEventListener("abort",fail);
    }
    function ok(){cleanup();resolve();}
    function fail(){cleanup();reject(Error("Couldn’t decode this clip. Try a shorter H.264 MP4."));}
    video.addEventListener(event,ok);video.addEventListener("error",fail);
    signal.addEventListener("abort",fail,{once:true});
  });
}
async function scan(){
  if(job){cancel();message("Analysis stopped.");return;}
  const from=Number(el("start").value),to=Number(el("end").value);
  if(!side.value||!agent.value){message("Choose the agent you played and your side.");return;}
  if(!el("start").value||!el("end").value||from<0||to-from<.4||to-from>90||to>player.duration+.01){
    message("Choose a valid interval of up to 90 seconds within the clip.");return;
  }
  const token=session,ctrl=job=new AbortController();
  const scanVideo=document.createElement("video");
  const progress=el("progress"),canvas=document.createElement("canvas");
  canvas.width=1280;canvas.height=720;
  const ctx=canvas.getContext("2d",{willReadFrequently:true});
  for(const input of [agent,side,el("start"),el("end")])input.disabled=true;
  player.pause();player.currentTime=from;
  progress.hidden=false;progress.value=0;put("analyze","Cancel");
  const rows=[];
  draw({events:[],points:[]},from,to,false);
  try{
    message("Reading your HUD…");
    scanVideo.muted=true;scanVideo.playsInline=true;scanVideo.preload="auto";
    const ready=waitFor(scanVideo,"loadeddata",ctrl.signal);
    scanVideo.src=url;scanVideo.load();await ready;
    for(let ms=Math.round(from*1000);ms<Math.round(to*1000)-15;ms+=200){
      if(ctrl.signal.aborted||token!==session)return;
      if(Math.abs(scanVideo.currentTime-ms/1000)>.001){
        const ready=waitFor(scanVideo,"seeked",ctrl.signal);
        scanVideo.currentTime=ms/1000;await ready;
      }
      ctx.drawImage(scanVideo,0,0,1280,720);
      rows.push(reader.read(ctx.getImageData(0,0,1280,720).data,agent.value,ms));
      progress.value=(ms/1000-from)/(to-from);
      if(rows.length%5===0)message("Reading your HUD · "+Math.round(progress.value*100)+"%");
    }
    if(ctrl.signal.aborted||token!==session)return;
    const result=reader.analyze(rows,side.value,Math.round(to*1000));
    const first=result.points.find(p=>p.prob!=null);
    draw(result,from,to);
    if(first){
      player.currentTime=first.ms/1000;
      message("Analysis ready · "+result.events.length+" observed changes. Press play or select a change below.");
    }else message("No reliable win estimate. Try a continuous first-person round with visible portraits and timer. Unreadable frames and round clock readings below 15 seconds are skipped.");
  }catch(e){if(!ctrl.signal.aborted)message(e.message);}
  finally{scanVideo.removeAttribute("src");scanVideo.load();if(job===ctrl)cancel();}
}
for(const name of Object.keys(DATA.agents).sort())agent.add(new Option(name,name));
agent.insertBefore(new Option("Choose agent","",true,true),agent.firstChild);agent.value="";
for(const demo of DATA.examples){
  const b=txt("button",demo.title);b.onclick=()=>example(demo);el("examples").append(b);
}
put("model","Experimental XGBoost · "+DATA.rounds+" tournament rounds · "+DATA.brier.toFixed(4)+" holdout Brier. Performance on personal clips is unverified.");
el("choose").onclick=()=>el("file").click();
el("file").onchange=e=>{const f=e.target.files[0];if(f)openVideo(f);e.target.value="";};
el("analyze").onclick=scan;
for(const input of [agent,side,el("start"),el("end")])input.onchange=()=>{
  if(local&&active?.scanned){draw({points:[],events:[]},0,player.duration,false);message("Settings changed. Analyze again.");}
};
el("scrub").oninput=e=>{player.pause();player.currentTime=Number(e.target.value);render();};
for(const event of ["timeupdate","seeked","loadeddata","pause"])player.addEventListener(event,render);
player.addEventListener("play",function update(){
  if(player.paused)return;
  if(active?.scanned&&local&&player.currentTime>=active.end){player.pause();return;}
  render();requestAnimationFrame(update);
});
document.addEventListener("dragover",e=>{e.preventDefault();el("drop").hidden=false;});
document.addEventListener("dragleave",e=>{if(!e.relatedTarget)el("drop").hidden=true;});
document.addEventListener("drop",e=>{e.preventDefault();el("drop").hidden=true;const f=e.dataTransfer.files[0];if(f)openVideo(f);});
example(DATA.examples[0]);
