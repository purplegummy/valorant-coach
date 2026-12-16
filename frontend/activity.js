"use strict";
// Use the same published playlist and selection as the replay player.
(()=>{
  const panel=$("activity"), vod=$("noteVod"), draft=$("noteText");
  let snapshots=[], notes=[], videos=[], context="", busy=false;
  const gb=n=>(n/1e9).toFixed(2)+" GB";
  const number=n=>n?.toLocaleString()??"—";
  const stale=(stamp,seconds)=>Date.now()-Date.parse(stamp)>seconds*1000;
  function el(tag,text,cls){
    const node=document.createElement(tag);
    if(text!==undefined)node.textContent=text;
    if(cls)node.className=cls;
    return node;
  }
  function metric(label,value,hint,frac){
    const box=el("div");
    box.append(el("small",label),el("strong",value),el("small",hint));
    if(Number.isFinite(frac)){
      const bar=el("progress");
      bar.value=frac;bar.setAttribute("aria-label",label);box.append(bar);
    }
    return box;
  }
  function showNotes(){
    const list=notes.filter(n=>n.vod===vod.value);
    put("noteCount",notes.length?notes.length+" saved":"");
    $("noteList").replaceChildren(...list.map(n=>{
      const row=el("div");
      row.append(el("small",n.context+" · "+new Date(n.created).toLocaleString()),el("div",n.body));
      return row;
    }));
    if(!list.length)put("noteList","No notes for this broadcast yet.");
  }
  function stamp(){
    if(!item || !videos.some(v=>v.id===vod.value && v.source===item.source))return "Broadcast";
    return item.map+" R"+item.number+" · "+clock(item.start_ms/1000+video.currentTime)+
      " · "+checkpoint.selectedOptions[0].text.replace(" · latest","")+" · "+model.selectedOptions[0].text;
  }
  function follow(){
    if(draft.value || $("notebook").open)return;
    const current=videos.find(v=>v.source===item?.source);
    if(current)vod.value=current.id;
    showNotes();
  }
  function writeFor(id){
    if(draft.value && vod.value!==id){
      put("noteState","Save or clear your current draft first.");
    }else if(!draft.value){
      vod.value=id;context="";put("noteState","");showNotes();
    }
    $("notebook").open=true;
    video.pause();draft.focus();
  }
  vod.onchange=()=>{context="";put("noteState","");showNotes();};
  draft.oninput=()=>{
    if(!draft.value)context="";
    else if(!context)context=stamp();
    vod.disabled=!!draft.value;put("noteState",context);
  };
  $("noteForm").onsubmit=async e=>{
    e.preventDefault();
    if(!draft.value.trim()||busy)return;
    busy=true;draft.readOnly=true;
    try{
      const response=await fetch("/notes.json",{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({vod:vod.value,context:context||stamp(),body:draft.value.trim()})});
      if(!response.ok)throw Error();
      notes=await response.json();draft.value=context="";vod.disabled=false;showNotes();
      put("noteState","Saved on this PC");
    }catch{put("noteState","Save failed. Your draft is still here.");}
    finally{busy=false;draft.readOnly=false;}
  };
  document.addEventListener("roundchange",follow);
  document.addEventListener("checkpoints",()=>{
    snapshots=checkpoints;
    if(snapshots[0].report.player_pov)return;
    panel.hidden=false;
    $("reviews").replaceChildren(...snapshots.map(({report:r,items:clips},i)=>{
      const btn=el("button",undefined,"reviewRow");
      const meta=el("span");
      meta.append(el("b",checkpoint.options[i].text),el("small",number(r.examples)+" observations · "+clips.length+" clips"));
      btn.append(meta,el("span",r.brier.xgboost.toFixed(4)),el("span","Review →"));
      btn.onclick=()=>{
        panel.open=false;checkpoint.selectedIndex=i;switchCheckpoint();
        $("board").scrollIntoView({block:"start"});
      };
      return btn;
    }));
    update();
  });
  function row(v,updated){
    const dl=v.status==="Downloading", text=el("div"), line=el("div",undefined,"activityRow");
    const pct=v.total?Math.min(100,100*v.size/v.total):null;
    const paused=(dl||v.status==="Connecting")&&stale(updated,90);
    const state=v.status==="Downloaded"&&v.source
      ?(snapshots[0].report.sources.includes(v.source)?"In published model":"Downloaded · Registered for extraction")
      :v.status;
    const details=[paused?"No recent update":state,pct!=null?pct.toFixed(1)+"%":"",
      v.size?gb(v.size)+(v.total?" / "+gb(v.total):""):"",
      !paused&&v.speed?(v.speed/1e6).toFixed(1)+" MB/s":"",
      !paused&&v.eta?"~"+Math.ceil(v.eta/60)+" min":""].filter(Boolean);
    text.append(el("b",v.title),el("small",details.join(" · ")));
    const button=el("button","Notes","outline");
    button.onclick=()=>writeFor(v.id);
    line.append(text,button);return line;
  }
  async function update(){
    const active=snapshots[0]?.report;
    if(document.hidden||!active||active.player_pov)return;
    try{
      const response=await fetch("/activity.json",{cache:"no-store"});
      if(!response.ok)throw Error();
      const {videos:queue,updated,free,expansion:x}=await response.json();
      if(queue.map(v=>v.id).join()!==videos.map(v=>v.id).join()){
        const previous=vod.value;
        vod.replaceChildren(...queue.map(v=>new Option(v.title,v.id)));
        if(previous)vod.value=previous;
      }
      const initial=!videos.length;
      videos=queue;
      if(initial)follow();
      $("notebook").hidden=false;
      const live=queue.find(v=>v.status==="Downloading");
      const pct=live?.total?Math.min(100,100*live.size/live.total):null;
      const dl=live?(stale(updated,90)?"Stale download":pct!=null?pct.toFixed(1)+"%":gb(live.size)):"Idle";
      const current=x.status==="extracting"&&stale(x.updated,300)?"No recent update":x.status;
      const rounds=x.queued?x.processed+" / "+x.queued:"Waiting";
      put("liveSummary","Download "+dl+"  ·  "+rounds+" rounds processed  ·  "+active.rounds+" trained");
      put("disk",gb(free)+" free");
      $("metrics").replaceChildren(
        metric("Download",dl,live?.title??"Check the queue below",pct!=null?pct/100:undefined),
        metric("Round extraction",rounds,current+" · "+number(x.total_rows)+" observations",x.processed/x.queued),
        metric("Published model",number(active.rounds)+" rounds",number(active.examples)+" training observations"),
        metric("Holdout Brier",active.brier.xgboost.toFixed(4),"Full XGBoost · 0.2500 at 50%"));
      const focus=[...$("downloads").querySelectorAll("button")].indexOf(document.activeElement);
      $("downloads").replaceChildren(...queue.map(v=>row(v,updated)));
      if(focus>=0)$("downloads").querySelectorAll("button")[focus]?.focus({preventScroll:true});
      if(!busy){
        const r=await fetch("/notes.json");
        if(!r.ok)throw Error();
        const entries=await r.json();
        if(!busy && entries.length>=notes.length){notes=entries;showNotes();}
      }
    }catch{put("liveSummary","Update unavailable · retrying");}
  }
  panel.open=new URLSearchParams(location.search).has("activity");
  panel.ontoggle=()=>{if(panel.open){video.pause();update();}};
  $("notebook").ontoggle=()=>{if($("notebook").open)video.pause();};
  setInterval(update,6000);
  document.addEventListener("visibilitychange",update);
})();
