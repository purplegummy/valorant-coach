"use strict";
const $=id=>document.getElementById(id), video=$("player");
const put=(id,s)=>{if($(id).textContent!==s)$(id).textContent=s;};
let stream,buffer,generation,lastFile,lastAppend=0,busy=false,online=false;
let rows=[],lastRow,events=[],playing=false,link,failures=0;
let silent=false;
const reasons={missing_broadcast_header:"Waiting for the tournament HUD.",no_roster:"Waiting for both live rosters.",unknown_team:"No clear first-person team color.",unknown_portrait:"Waiting for a clear player portrait.",confirming:"Confirming the live counts.",switch:"Camera switch · confirming player.",clock:"Timer unclear or below 15 seconds.",scored:"Live estimate · current player perspective.",no_ability_hud:"Waiting for a first-person view.",no_round_hud:"Waiting for live round play."};
function status(s){put("status",s);}
function overlay(s){$("overlay").hidden=!s;put("overlay",s);}
function once(obj,name){
  return new Promise((ok,fail)=>{
    function clear(){clearTimeout(timer);obj.removeEventListener(name,success);obj.removeEventListener("error",error);}
    function success(){clear();ok();}
    function error(){clear();fail(Error("Media unavailable"));}
    const timer=setTimeout(error,8000);obj.addEventListener(name,success);obj.addEventListener("error",error);
  });
}
async function binary(name){
  const r=await fetch("/media/"+generation+"/"+name,{cache:"no-store",signal:AbortSignal.timeout(8000)});
  if(!r.ok)throw Error("Video buffer expired");
  return r.arrayBuffer();
}
// Our FFmpeg muxer maps video first and optional AAC second. If audio stops,
// ignore track 2 without shifting the video sample offsets or HUD timestamps.
function videoOnly(bytes){
  const view=new DataView(bytes);
  function boxes(start,end){
    for(let i=start;i+8<=end;){
      const size=view.getUint32(i);
      if(size<8||size>end-i)throw Error("Invalid live fragment");
      const type=String.fromCharCode(...new Uint8Array(bytes,i+4,4));
      if(type==="moov"||type==="mvex"||type==="moof")boxes(i+8,i+size);
      let track;
      if(type==="trak")track=view.getUint32(i+(view.getUint8(i+16)===1?36:28));
      if(type==="traf")track=view.getUint32(i+20);
      if(type==="trex"||type==="sidx")track=view.getUint32(i+12);
      if(track===2)view.setUint32(i+4,0x66726565); // MP4 free box
      i+=size;
    }
  }
  boxes(0,bytes.byteLength);
  return bytes;
}
async function append(bytes){
  buffer.appendBuffer(silent?videoOnly(bytes):bytes);
  await once(buffer,"updateend");
}
function reset(){
  buffer=null;generation=null;playing=false;rows=[];events=[];lastFile=null;
  video.pause();video.removeAttribute("src");video.load();if(link)URL.revokeObjectURL(link);
  link=null;stream=null;lastRow=false;
}
async function init(state,forceSilent=false){
  reset();
  silent=forceSilent||!state.audio;
  generation=state.generation;
  stream=new MediaSource();
  const open=once(stream,"sourceopen");
  link=URL.createObjectURL(stream);
  video.src=link;
  await open;
  const type='video/mp4; codecs="'+state.codec+(silent?'':',mp4a.40.2')+'"';
  if(!MediaSource.isTypeSupported(type))throw Error("Use Chrome or Edge for live playback.");
  buffer=stream.addSourceBuffer(type);
  await append(await binary("init.mp4"));
}
function edge(){const b=video.buffered;return b.length?b.end(b.length-1):0;}
function jump(){
  const b=video.buffered;
  if(!b.length)return;
  const start=b.start(b.length-1);
  video.currentTime=Math.max(start+.06,edge()-6);
  playing=true;
  video.play().catch(()=>status("Press play to watch"));
}
$("go").onclick=()=>{if(silent||video.error||!video.buffered.length){location.reload();return;}jump();};
async function poll(){
  if(busy)return;
  busy=true;
  try{
    const response=await fetch("/state",{cache:"no-store",signal:AbortSignal.timeout(5000)});
    if(!response.ok)throw Error("Reader unavailable");
    const data=await response.json();
    put("info","XGBoost · "+(data.rounds??"…")+" tournament rounds. Readings come from the broadcast HUD five times per second. Ability and elimination labels are estimates.");
    if(!data.segments.length){
      online=false;status(data.status);overlay(data.status);
      if(generation)reset();
      return;
    }
    if(!window.MediaSource)throw Error("Use desktop Chrome or Edge.");
    const segments=data.segments,latest=segments.at(-1);
    if(generation!==data.generation||!buffer||video.error||(lastFile&&!segments.some(s=>s.name===lastFile))){
      overlay("Syncing video and HUD…");
      await init(data);
    }
    let missing;
    if(lastFile)missing=segments.slice(segments.findIndex(s=>s.name===lastFile)+1);
    else {
      missing=segments.filter(s=>s.end>latest.end-10);
      rows=segments.slice(0,segments.length-missing.length).flatMap(s=>s.rows);
      events=rows.flatMap(r=>r.events.map(label=>({t:r.t,label})));
    }
    for(const s of missing){
      if(s.end<=s.start)continue;
      await append(await binary(s.name));
      rows.push(...s.rows);
      for(const row of s.rows)for(const label of row.events)events.push({t:row.t,label});
      lastFile=s.name;lastAppend=Date.now();
      rows=rows.filter(r=>r.t>s.end-90);
      events=events.filter(e=>e.t>s.end-90);
    }
    // MediaSource reports only the intersection of audio and video ranges.
    if(!silent&&missing.length&&(!edge()||latest.end-edge()>7)){
      online=false;status("Audio interrupted");overlay("Switching to video only…");
      await init(data,true);
      return;
    }
    const ranges=video.buffered;
    if(!ranges.length){
      online=false;status("Buffering");overlay("Waiting for playable video…");
      return;
    }
    if(!playing)jump();
    if(edge()-video.currentTime>65 || (ranges.length>1&&!video.paused&&
      video.readyState<3&&video.currentTime<ranges.start(ranges.length-1)))jump();
    if(edge()>80&&video.buffered.length&&video.buffered.start(0)<edge()-80){
      buffer.remove(0,edge()-70);await once(buffer,"updateend");
    }
    online=Date.now()-lastAppend<17000;
    overlay(online?"":"Waiting for the next video segment…");
    failures=0;
    if(!online)status("Signal delayed");
  }catch(err){
    online=false;failures++;
    status("Reconnecting");overlay(err.message+" · Retrying…");
    if(failures>=2||!buffer||video.error)reset();
  }finally{busy=false;}
}
function plot(now){
  const canvas=$("chart"),ctx=canvas.getContext("2d"),w=canvas.clientWidth,h=canvas.clientHeight;
  canvas.width=w*2;canvas.height=h*2;ctx.scale(2,2);
  for(const y of [1,h/2,h-1]){ctx.fillStyle="#ffffff1a";ctx.fillRect(0,y,w,1);}
  let prev;
  ctx.beginPath();ctx.strokeStyle="#c2f76b";ctx.lineWidth=2;ctx.lineJoin="round";
  for(const r of rows){
    if(r.t>now)break;
    if(r.t<now-60||r.attack==null){prev=null;continue;}
    const x=w*(1+(r.t-now)/60),y=2+(h-4)*(1-r.attack/100);
    if(prev&&prev.side===r.side&&prev.agent===r.agent&&r.t-prev.t<.45)ctx.lineTo(x,y);
    else ctx.moveTo(x,y);
    ctx.lineTo(Math.min(w,x+w/300),y);prev=r;
  }
  ctx.stroke();
}
function render(){
  const now=video.currentTime;
  const r=rows.findLast(r=>r.t<=now&&now-r.t<.42);
  if(online&&playing)status(video.paused?"Paused":video.readyState<3?"Buffering":"● LIVE · "+Math.round(Math.max(0,edge()-now))+"s behind buffer edge"+(silent?" · Video only":""));
  if(r===lastRow&&r)return;
  lastRow=r;
  const a=r?.attack;
  put("chance",a==null?"—":a+"%");
  put("attack","Attack "+(a==null?"—":a+"%"));put("defense","Defense "+(a==null?"—":(100-a)+"%"));
  $("meter").classList.toggle("valid",a!=null);$("fill").style.width=(a??0)+"%";
  put("actor",r?.agent?r.agent+" · "+r.side:"Waiting for POV");
  put("clock",r?.phase==="planted"?"Planted":r?.clock==null?"":(r.estimated_clock?"≈ ":"")+Math.floor(r.clock/60)+":"+String(r.clock%60).padStart(2,"0"));
  put("score",r?.score?.join(" / ")??"—");
  put("alive",r?.alive?.join(" / ")??"—");put("hp",(r?.health??"—")+" / "+(r?.armor??"—"));
  put("why",reasons[r?.reason]??"Waiting for synchronized gameplay.");
  $("slots").replaceChildren(...Object.entries(r?.slots??{}).map(([name,n])=>{
    const tag=document.createElement("span");tag.className=n?"ready":"";
    tag.textContent=name+(n==null?" ?":n?" ✓":" · empty");return tag;
  }));
  put("window","Last 60 seconds");plot(now);
  const recent=events.filter(e=>e.t<=now&&now-e.t<=60).slice(-6).reverse();
  $("events").replaceChildren(...recent.map(e=>{
    const node=document.createElement("div"),age=document.createElement("time");
    age.textContent=Math.floor(now-e.t)+"s ago";node.append(age,document.createTextNode(e.label));return node;
  }));
  if(!recent.length)put("events","No confirmed events in the last minute.");
}
poll();setInterval(poll,750);setInterval(render,100);
