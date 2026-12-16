// Browser adapter for the original CHIMERA WASM engine, layout v1.
// Adapted from CHIMERA's C-ABI facade and gesture wire format.
// Copyright (c) 2026 Jameson Hodge. MIT; see ../LICENSE in this repository.
const KEYS = [
  "jaw","tbX","tbY","ttX","ttY","ttCurl","root","lipAp","lipProt","lipWidth",
  "labiodental","velum","larynx","epilarynx","ventricular","lateral","dorsum",
  "abduction","closure","breath","f0","vibrato"
];
export async function createChimeraSpeech(source) {
  let instance;
  if (source instanceof WebAssembly.Instance) instance = source;
  else if (source instanceof WebAssembly.Module) instance = await WebAssembly.instantiate(source,{});
  else {
    let bytes=source;
    if (typeof source === "string") {
      const res=await fetch(source);
      if(!res.ok) throw new Error("WASM download failed: HTTP "+res.status);
      bytes=await res.arrayBuffer();
    }
    ({instance}=await WebAssembly.instantiate(bytes,{}));
  }
  const x=instance.exports;
  if (x.chimera_layout_version?.()!==1 || x.chimera_gesture_record_size?.()!==272)
    throw new Error("Incompatible CHIMERA engine ABI");
  const enc=new TextEncoder(),dec=new TextDecoder();
  const call=(fn,args={})=>{
    const b=enc.encode(JSON.stringify({fn,...args}));
    const p=x.chimera_alloc(b.length);
    let status;
    try {
      new Uint8Array(x.memory.buffer,p,b.length).set(b);
      status=x.chimera_call(p,b.length);
    } finally {x.chimera_free(p,b.length);}
    const result=JSON.parse(dec.decode(new Uint8Array(x.memory.buffer,x.chimera_result_ptr(),x.chimera_result_len())));
    if(status!==0) throw new Error(result.error||JSON.stringify(result));
    return result;
  };
  function loadDictionaryText(text){return call("g2pLoad",{text});}
  async function loadDictionary(url){
    const response=await fetch(url);
    if(!response.ok)throw new Error("Dictionary download failed: HTTP "+response.status);
    const bytes=new Uint8Array(await response.arrayBuffer());
    const text=bytes[0]===31 && bytes[1]===139
      ?await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("gzip"))).text()
      :dec.decode(bytes);
    return loadDictionaryText(text);
  }
  async function render(text,{sampleRate=44100,pitch=130,rate=1,female=0,child=0,signal}={}){
    text=String(text).trim();
    if(!text||text.length>600)throw new Error("Enter 1–600 characters");
    if(!Number.isFinite(sampleRate)||sampleRate<16000||sampleRate>96000)throw new Error("Invalid sample rate");
    if(!Number.isFinite(pitch)||pitch<60||pitch>400||!Number.isFinite(rate)||rate<0.5||rate>2)
      throw new Error("Pitch 60–400 Hz; speed 0.5–2.0");
    if(![female,child].every(v=>Number.isFinite(v)&&v>=0&&v<=1))throw new Error("Invalid body mix");
    const body={female,child};
    const phrases=call("g2pPhrases",{text});
    const plan=call("planPhrases",{phrases,options:{body,t0:0,rate,f0:pitch,englishSpeech:true}});
    if(!plan.gestures.length||plan.gestures.length>4000||!Number.isFinite(plan.end)||plan.end>60)
      throw new Error("No speech plan or phrase too long");
    const n=plan.gestures.length;
    const h=x.engine_new(sampleRate);
    if(!h)throw new Error("Unable to create engine");
    try{
      x.engine_set_body(h,female,child);
      const dv=new DataView(x.memory.buffer,x.engine_records(h),n*272);
      for(let i=0;i<n;i++){
        const g=plan.gestures[i],o=i*272;
        [g.t0,g.t1,g.rampIn,g.rampOut,g.strength,g.speed??NaN,g.releaseHold??NaN,g.tag??NaN]
          .forEach((v,j)=>dv.setFloat64(o+j*8,v,true));
        KEYS.forEach((k,j)=>dv.setFloat64(o+64+j*8,g.targets[k]??NaN,true));
        dv.setUint8(o+240,255);
      }
      const off=x.engine_schedule(h,n,0.03,1);
      const frames=Math.ceil((off+plan.end+0.2)*sampleRate);
      if(!Number.isSafeInteger(frames)||frames<1||frames>sampleRate*61)throw new Error("Invalid output duration");
      const pcm=new Float32Array(frames);
      for(let done=0;done<frames;){
        if(signal?.aborted)throw new Error("Rendering cancelled");
        const count=Math.min(1024,frames-done);
        const ptr=x.engine_render(h,count);
        const chunk=new Float32Array(x.memory.buffer,ptr,count);
        for(const s of chunk)if(!Number.isFinite(s))throw new Error("Invalid synthesized sample");
        pcm.set(chunk,done);
        done+=count;
        if(done%(1024*16)===0)await new Promise(resolve=>setTimeout(resolve,0));
      }
      return {pcm,sampleRate,plan};
    }finally{x.engine_free(h);}
  }
  async function speak(text,audioContext,options={}){
    // Call from a user gesture so the AudioContext can resume on phones.
    await audioContext.resume();
    const result=await render(text,{...options,sampleRate:audioContext.sampleRate});
    const buffer=audioContext.createBuffer(1,result.pcm.length,result.sampleRate);
    buffer.copyToChannel(result.pcm,0);
    const node=audioContext.createBufferSource();
    node.buffer=buffer;
    node.connect(audioContext.destination);
    node.start();
    return {node,...result};
  }
  return {render,speak,loadDictionary,loadDictionaryText};
}
