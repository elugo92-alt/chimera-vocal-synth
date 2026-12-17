// Browser adapter for Spotify Basic Pitch and the Schufo lyrics alignment scorer.
import {outputToNotesPoly,addPitchBendsToNoteEvents,noteFramesToTime} from './toMidi';

export function resampleMono(samples, sourceRate, targetRate) {
  if (!samples.length || !(sourceRate > 0) || !(targetRate > 0)) throw Error('Invalid audio');
  if (sourceRate === targetRate) return Float32Array.from(samples);
  // Windowed-sinc resampling with an anti-aliasing cutoff.
  const ratio=sourceRate/targetRate, cutoff=Math.min(1,1/ratio)*0.94, radius=Math.ceil(12/cutoff);
  const result=new Float32Array(Math.floor(samples.length/ratio));
  for(let i=0;i<result.length;i++){
    const p=i*ratio, center=Math.floor(p); let sum=0, weight=0;
    for(let j=center-radius+1;j<=center+radius;j++){
      if(j<0||j>=samples.length)continue;
      const x=p-j, d=x/radius; if(Math.abs(d)>=1)continue;
      const s=Math.abs(x)<1e-8?cutoff:Math.sin(Math.PI*cutoff*x)/(Math.PI*x);
      const w=s*(0.5+0.5*Math.cos(Math.PI*d));
      sum+=samples[j]*w; weight+=w;
    }
    result[i]=weight?sum/weight:0;
  }
  return result;
}
export function magnitudeSpectrogram(samples) {
  const size=512,hop=256,frames=Math.floor((samples.length-size)/hop)+1;
  if(frames<1)throw Error('At least 32 ms of audio is required');
  const out=new Float32Array(frames*257),r=new Float64Array(size),im=new Float64Array(size);
  const rev=new Uint16Array(size),win=new Float64Array(size);
  for(let i=0;i<size;i++){
    let a=i,b=0;for(let j=0;j<9;j++){b=(b<<1)|(a&1);a>>=1;}rev[i]=b;
    win[i]=.5-.5*Math.cos(2*Math.PI*i/size);
  }
  for(let f=0;f<frames;f++){
    im.fill(0);
    for(let i=0;i<size;i++)r[rev[i]]=samples[f*hop+i]*win[i];
    for(let len=2;len<=size;len*=2){
      const half=len/2;
      for(let j=0;j<half;j++){
        const a=-2*Math.PI*j/len,c=Math.cos(a),s=Math.sin(a);
        for(let k=j;k<size;k+=len){
          const q=k+half,tr=c*r[q]-s*im[q],ti=s*r[q]+c*im[q];
          r[q]=r[k]-tr;im[q]=im[k]-ti;r[k]+=tr;im[k]+=ti;
        }
      }
    }
    for(let i=0;i<=256;i++)out[f*257+i]=Math.hypot(r[i],im[i]);
  }
  return {frames,data:out};
}
export function monotonePath(scores, frames, phones){
  if(frames<phones||phones<1||scores.length!==frames*phones)throw Error('Audio too short for phoneme sequence or bad score shape');
  let prev=new Float64Array(phones);prev.fill(-Infinity);prev[0]=scores[0];
  let next=new Float64Array(phones);const back=new Uint8Array(frames*phones);
  for(let t=1;t<frames;t++){
    for(let j=0;j<phones;j++){
      const stay=prev[j],advance=j?prev[j-1]:-Infinity;
      back[t*phones+j]=advance>stay?1:0;
      next[j]=scores[t*phones+j]+Math.max(stay,advance);
    }
    [prev,next]=[next,prev];
  }
  if(!Number.isFinite(prev[phones-1]))throw Error('No finite alignment path');
  const onset=new Float64Array(phones);let j=phones-1;
  for(let t=frames-1;t>0;t--)if(back[t*phones+j]){onset[j]=t*256/16000;j--;}
  if(j!==0)throw Error('Incomplete alignment path');
  return onset;
}
export function wordsToPhones(text, lookup, map){
  const words=String(text).toLowerCase().replaceAll('’',"'").match(/[a-z]+(?:'[a-z]+)*/g)||[];
  if(!words.length)throw Error('No English lyrics to align');
  const phones=['>'],wordSpans=[];
  for(const word of words){
    const entry=lookup(word);
    if(!entry)throw Error('Missing pronunciation: '+word);
    const ph=(Array.isArray(entry)?entry:String(entry).trim().split(/\s+/)).map(x=>String(x).toUpperCase().replace(/[012]$/,''));
    if(!ph.length||ph.some(p=>!Object.hasOwn(map,p)))throw Error('Unsupported pronunciation: '+word+' '+ph.join(' '));
    const start=phones.length;phones.push(...ph);const end=phones.length;phones.push('>');
    wordSpans.push({word,start,end});
  }
  return {phones,wordSpans};
}
export async function createAdvancedAnalysis(ort,{alignerBytes,pitchBytes,phonemeMap}){
  const options={executionProviders:['wasm'],graphOptimizationLevel:'all'};
  const align=await ort.InferenceSession.create(new Uint8Array(alignerBytes),options);
  const pitch=await ort.InferenceSession.create(new Uint8Array(pitchBytes),options);
  return {
    async alignLyrics(samples, rate, text, lookup, {offset=0}={}){
      const {phones,wordSpans}=wordsToPhones(text,lookup,phonemeMap);
      const mono=resampleMono(samples,rate,16000), {frames,data}=magnitudeSpectrogram(mono);
      if(frames<phones.length)throw Error('Too many phonemes for selected audio');
      if(frames*phones.length>15000000)throw Error('Align a shorter excerpt or per phrase to limit memory');
      const result=await align.run({spectrogram:new ort.Tensor('float32',data,[frames,257]),phoneme_ids:new ort.Tensor('int64',BigInt64Array.from(phones,p=>BigInt(phonemeMap[p])),[phones.length])});
      const score=result.scores;
      if(score.dims[0]!==frames||score.dims[1]!==phones.length)throw Error('Unexpected alignment output');
      const start=monotonePath(score.data,frames,phones.length);
      const duration=samples.length/rate;
      const phonemes=phones.map((phone,i)=>({phone,start:offset+start[i],end:offset+(i+1<phones.length?start[i+1]:duration)}));
      const words=wordSpans.map(w=>({word:w.word,start:offset+start[w.start],end:offset+start[w.end],phonemes:phonemes.slice(w.start,w.end)}));
      return {words,phonemes,method:'pretrained singing phoneme scorer + monotone DTW'};
    },
    async detectMelody(samples,rate,{offset=0,onsetThreshold=.5,frameThreshold=.3,minFrames=5,minFreq=null,maxFreq=null,onProgress=()=>{},isCancelled=()=>false}={}){
      const audio=resampleMono(samples,rate,22050),W=43844,H=36164,over=15;
      if(audio.length<256)throw Error('Selected audio too short');
      const limit=Math.floor(audio.length/H*142);
      const note=[], onset=[], contour=[];
      for(let start=-3840;note.length<limit;start+=H){
        if(isCancelled())throw Error('Cancelled');
        const window=new Float32Array(W),a=Math.max(start,0),b=Math.min(audio.length,start+W);
        if(b>a)window.set(audio.subarray(a,b),a-start);
        const result=await pitch.run({'serving_default_input_2:0':new ort.Tensor('float32',window,[1,W,1])});
        const append=(name,bins,arr)=>{
          const val=result[name];if(!val||val.dims.at(-1)!==bins||val.dims.at(-2)!==172)throw Error('Unexpected Basic Pitch output: '+name);
          for(let i=over;i<172-over&&arr.length<limit;i++)arr.push(Array.from(val.data.subarray(i*bins,(i+1)*bins)));
        };
        append('StatefulPartitionedCall:1',88,note);append('StatefulPartitionedCall:2',88,onset);append('StatefulPartitionedCall:0',264,contour);
        onProgress(Math.min(1,note.length/limit));
        await new Promise(r=>setTimeout(r,0));
      }
      const events=outputToNotesPoly(note,onset,onsetThreshold,frameThreshold,minFrames,true,maxFreq,minFreq);
      const duration=samples.length/rate;
      return noteFramesToTime(addPitchBendsToNoteEvents(contour,events)).map(n=>{
        const start=Math.max(0,n.startTimeSeconds),end=Math.min(duration,n.startTimeSeconds+n.durationSeconds);
        return {...n,start:offset+start,end:offset+end};
      }).filter(n=>n.end>n.start).sort((a,b)=>a.start-b.start||a.pitchMidi-b.pitchMidi);
    },
    async release(){await align.release();await pitch.release();}
  };
}
