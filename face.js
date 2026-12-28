/* 臉部工具：找臉、判斷閉眼和表情、美顏。全部在使用者的裝置上執行。
   模型：YuNet 找臉、MediaPipe Face Mesh 478 點、MediaPipe Blendshapes 表情。 */
window.FaceKit=(()=>{
const clamp=(v,a,b)=>v<a?a:v>b?b:v,ss=(a,b,x)=>{x=clamp((x-a)/(b-a),0,1);return x*x*(3-2*x)};
const mk=(w,h)=>{const c=document.createElement('canvas');c.width=w;c.height=h;return c},cx=c=>c.getContext('2d',{willReadFrequently:true});
const url=f=>new URL(f,document.baseURI).href;
let ortP=null,mod=null;
// 執行模型用的引擎，景深和臉部共用
function engine(){return ortP||(ortP=(async()=>{if(!window.ort)await new Promise((ok,no)=>{const e=document.createElement('script');e.src=url('ort.wasm.min.js');e.onload=ok;e.onerror=no;document.head.append(e)});ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths=url('./');return ort})().catch(e=>{ortP=null;throw e}))}
async function session(f){const o=await engine(),r=await fetch(url(f));if(!r.ok)throw Error(f);return o.InferenceSession.create(new Uint8Array(await r.arrayBuffer()),{executionProviders:['wasm']})}
const models=()=>mod||(mod=(async()=>({det:await session('face-find.onnx'),mesh:await session('face-mesh.onnx'),expr:await session('face-expr.onnx')}))().catch(e=>{mod=null;throw e}));
const wait=()=>new Promise(r=>setTimeout(r));

/* ---------- 找臉 ---------- */
async function detect(m,src,sx,sy,sw,sh){const N=640,k=N/Math.max(sw,sh),c=mk(N,N),x=cx(c);x.imageSmoothingQuality='high';x.drawImage(src,sx,sy,sw,sh,0,0,sw*k,sh*k);const d=x.getImageData(0,0,N,N).data,t=new Float32Array(3*N*N),n=N*N;
 for(let i=0;i<n;i++){t[i]=d[i*4+2];t[n+i]=d[i*4+1];t[2*n+i]=d[i*4]}
 const o=await m.det.run({input:new ort.Tensor('float32',t,[1,3,N,N])}),out=[];
 for(const s of[8,16,32]){const C=o['cls_'+s].data,O=o['obj_'+s].data,B=o['bbox_'+s].data,K=o['kps_'+s].data,w=N/s;for(let i=0;i<w*w;i++){const v=Math.sqrt(clamp(C[i],0,1)*clamp(O[i],0,1));if(v<.72)continue;const a=i%w,b=i/w|0,W=Math.exp(B[i*4+2])*s,H=Math.exp(B[i*4+3])*s,p=[];for(let z=0;z<5;z++)p.push([(K[i*10+z*2]+a)*s/k+sx,(K[i*10+z*2+1]+b)*s/k+sy]);
  out.push({v,x:((a+B[i*4])*s-W/2)/k+sx,y:((b+B[i*4+1])*s-H/2)/k+sy,w:W/k,h:H/k,p})}}return out}
function nms(a){a.sort((p,q)=>q.v-p.v);const o=[];for(const b of a)if(!o.some(q=>{const w=Math.min(b.x+b.w,q.x+q.w)-Math.max(b.x,q.x),h=Math.min(b.y+b.h,q.y+q.h)-Math.max(b.y,q.y);if(w<=0||h<=0)return false;const i=w*h;return i/(b.w*b.h+q.w*q.h-i)>.3||i/Math.min(b.w*b.h,q.w*q.h)>.65}))o.push(b);return o}
/* ---------- 臉上 478 點 ---------- */
async function mesh(m,src,W,H,cxx,cy,size,ang){const N=256,c=mk(N,N),x=cx(c);x.fillStyle='#777';x.fillRect(0,0,N,N);x.imageSmoothingQuality='high';x.translate(N/2,N/2);x.scale(N/size,N/size);x.rotate(-ang);x.translate(-cxx,-cy);x.drawImage(src,0,0,W,H);const d=x.getImageData(0,0,N,N).data,t=new Float32Array(3*N*N);for(let i=0;i<N*N;i++)for(let z=0;z<3;z++)t[i*3+z]=d[i*4+z]/255;
 const inn=m.mesh.inputNames[0],o=await m.mesh.run({[inn]:new ort.Tensor('float32',t,[1,N,N,3])});let L=null,score=1;for(const n of m.mesh.outputNames){const q=o[n].data;if(q.length===1434)L=q;else if(n===m.mesh.outputNames[1])score=q[0]}
 const s=Math.sin(ang),C=Math.cos(ang),p=new Float32Array(956),raw=new Float32Array(956);for(let i=0;i<478;i++){const u=L[i*3],v=L[i*3+1];raw[i*2]=u;raw[i*2+1]=v;const a=(u/N-.5)*size,b=(v/N-.5)*size;p[i*2]=cxx+a*C-b*s;p[i*2+1]=cy+a*s+b*C}return{p,raw,score}}
const SUB=[0,1,4,5,6,7,8,10,13,14,17,21,33,37,39,40,46,52,53,54,55,58,61,63,65,66,67,70,78,80,81,82,84,87,88,91,93,95,103,105,107,109,127,132,133,136,144,145,146,148,149,150,152,153,154,155,157,158,159,160,161,162,163,168,172,173,176,178,181,185,191,195,197,234,246,249,251,263,267,269,270,276,282,283,284,285,288,291,293,295,296,297,300,308,310,311,312,314,317,318,321,323,324,332,334,336,338,356,361,362,365,373,374,375,377,378,379,380,381,382,384,385,386,387,388,389,390,397,398,400,402,405,409,415,454,466,468,469,470,471,472,473,474,475,476,477];
const dist=(p,a,b)=>Math.hypot(p[a*2]-p[b*2],p[a*2+1]-p[b*2+1]);
async function faces(src){const m=await models(),W=src.naturalWidth||src.width,H=src.naturalHeight||src.height,L=Math.max(W,H);let D=await detect(m,src,0,0,W,H);await wait();
 // 大合照的臉很小，再切成四塊各找一次
 if(L>1000)for(const a of[0,.42])for(const b of[0,.42]){D.push(...(await detect(m,src,W*a,H*b,W*.58,H*.58)).filter(q=>{const e=4*L/1600;return!((a===0&&q.x+q.w>W*.58-e)||(a>0&&q.x<W*.42+e)||(b===0&&q.y+q.h>H*.58-e)||(b>0&&q.y<H*.42+e))}));await wait()}
 D=nms(D).filter(q=>q.w>Math.max(14,L*.009)).sort((a,b)=>b.w*b.h-a.w*a.h).slice(0,40).sort((a,b)=>a.x-b.x);const out=[];
 for(const q of D){let ang=Math.atan2(q.p[1][1]-q.p[0][1],q.p[1][0]-q.p[0][0]),r=await mesh(m,src,W,H,q.x+q.w/2,q.y+q.h/2,Math.max(q.w,q.h)*1.5,ang);
  if(r.score<.3)continue;const box=p=>{let a=1e9,b=1e9,c=-1e9,d=-1e9;for(let i=0;i<468;i++){a=Math.min(a,p[i*2]);c=Math.max(c,p[i*2]);b=Math.min(b,p[i*2+1]);d=Math.max(d,p[i*2+1])}return[a,b,c,d]};
  let b=box(r.p);ang=Math.atan2(r.p[263*2+1]-r.p[33*2+1],r.p[263*2]-r.p[33*2]);r=await mesh(m,src,W,H,(b[0]+b[2])/2,(b[1]+b[3])/2,Math.max(b[2]-b[0],b[3]-b[1])*1.5,ang);if(r.score<.3)continue;b=box(r.p);
  const t=new Float32Array(292);SUB.forEach((i,j)=>{t[j*2]=r.raw[i*2];t[j*2+1]=r.raw[i*2+1]});const e=Object.values(await m.expr.run({[m.expr.inputNames[0]]:new ort.Tensor('float32',t,[1,146,2])}))[0].data,p=r.p;
  const eye=(a,b,c,d,o,i)=>(dist(p,a,b)+dist(p,c,d))/2/dist(p,o,i),l=dist(p,1,234),R=dist(p,1,454),lm=new Float32Array(956);for(let i=0;i<956;i++)lm[i]=p[i]/L;
  out.push({lm,px:b[2]-b[0],box:b.map(v=>v/L),v:q.v,score:r.score,blink:[e[9],e[10]],down:(e[11]+e[12])/2,squint:(e[19]+e[20])/2,jaw:e[25],smile:(e[44]+e[45])/2,pucker:e[38],press:(e[36]+e[37])/2,ear:[eye(159,145,158,153,33,133),eye(386,374,385,380,362,263)],turn:Math.abs(l-R)/(l+R),mouth:dist(p,13,14)/dist(p,61,291)});await wait()}
 return out}

/* ---------- 美顏 ---------- */
const OVAL=[10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109],EYES=[[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],[362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382]],BROW=[[70,63,105,66,107,55,65,52,53,46],[300,293,334,296,336,285,295,282,283,276]],LIPO=[61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146],LIPI=[78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95],NOSE=[98,97,2,326,327,294,278,344,1,115,48,64];
function box(a,w,h,r){r=Math.max(1,Math.round(r));const t=new Float32Array(a.length),o=new Float32Array(a.length);
 for(let y=0;y<h;y++){let s=0,n=0;const q=y*w;for(let x=0;x<Math.min(r,w);x++){s+=a[q+x];n++}for(let x=0;x<w;x++){if(x+r<w){s+=a[q+x+r];n++}if(x-r-1>=0){s-=a[q+x-r-1];n--}t[q+x]=s/n}}
 for(let x=0;x<w;x++){let s=0,n=0;for(let y=0;y<Math.min(r,h);y++){s+=t[y*w+x];n++}for(let y=0;y<h;y++){if(y+r<h){s+=t[(y+r)*w+x];n++}if(y-r-1>=0){s-=t[(y-r-1)*w+x];n--}o[y*w+x]=s/n}}return o}
const blur=(a,w,h,r)=>box(box(a,w,h,r*.6),w,h,r*.6);
const SKIN=['smooth','spot','wrinkle','even','lift','lip','blush'],SHAPE=['slim','chin','eye','nose','smile','lift'];
const fresh=()=>({smooth:0,spot:0,wrinkle:0,even:0,lift:0,slim:0,chin:0,eye:0,nose:0,smile:0,lip:0,blush:0});
const any=(f,k)=>f&&k.some(q=>f[q]);
function beautify(im,fs,fb){if(!fs||!fb)return im;fs.forEach((f,i)=>{if(any(fb[i],SKIN))one(im,f,fb[i])});return im}
function one(im,F,f){const W=im.width,H=im.height,L=Math.max(W,H),bw=(F.box[2]-F.box[0])*L,bh=(F.box[3]-F.box[1])*L,x0=Math.max(0,Math.floor(F.box[0]*L-bw*.12)),y0=Math.max(0,Math.floor(F.box[1]*L-bh*.12)),x1=Math.min(W,Math.ceil(F.box[2]*L+bw*.12)),y1=Math.min(H,Math.ceil(F.box[3]*L+bh*.12)),cw=x1-x0,ch=y1-y0;if(cw<12||ch<12)return;
 const k=Math.min(1,620/Math.max(cw,ch)),w=Math.max(8,Math.round(cw*k)),h=Math.max(8,Math.round(ch*k)),src=mk(cw,ch);cx(src).putImageData(im,-x0,-y0,x0,y0,cw,ch);let lo=src;if(k<1){lo=mk(w,h);const x=cx(lo);x.imageSmoothingQuality='high';x.drawImage(src,0,0,w,h)}
 const d=cx(lo).getImageData(0,0,w,h).data,n=w*h,Y=new Float32Array(n),U=new Float32Array(n),V=new Float32Array(n);for(let i=0;i<n;i++){const r=d[i*4],g=d[i*4+1],b=d[i*4+2];Y[i]=.299*r+.587*g+.114*b;U[i]=b-Y[i];V[i]=r-Y[i]}
 const kx=w/cw,ky=h/ch,X=i=>(F.lm[i*2]*L-x0)*kx,Q=i=>(F.lm[i*2+1]*L-y0)*ky,fw=bw*kx,s=f=>f/100;
 const draw=fn=>{const c=mk(w,h),x=cx(c);x.fillStyle='#000';x.fillRect(0,0,w,h);fn(x,(a,col,lw)=>{x.beginPath();a.forEach((i,j)=>j?x.lineTo(X(i),Q(i)):x.moveTo(X(i),Q(i)));x.closePath();x.fillStyle=x.strokeStyle=col;x.fill();if(lw){x.lineWidth=lw*fw;x.lineJoin='round';x.stroke()}},(a,b,r,v)=>{const g=x.createRadialGradient(a,b,0,a,b,r*fw);g.addColorStop(0,`rgba(255,255,255,${v})`);g.addColorStop(.5,`rgba(255,255,255,${v*.55})`);g.addColorStop(1,'rgba(255,255,255,0)');x.fillStyle=g;x.fillRect(0,0,w,h)});const q=x.getImageData(0,0,w,h).data,o=new Float32Array(n);for(let i=0;i<n;i++)o[i]=q[i*4]/255;return o};
 // 皮膚範圍：臉的輪廓，扣掉眼睛、眉毛、嘴唇、鼻孔，再用膚色排除頭髮和眼鏡
 let S=blur(draw((x,p)=>{p(OVAL,'#fff');for(const e of EYES)p(e,'#000',.035);for(const e of BROW)p(e,'#000',.02);p(LIPO,'#000',.025);p(NOSE.slice(0,5),'#000',.03)}),w,h,fw*.02);
 let mu=0,mv=0,my=0,c=0;for(const i of[50,280,101,330,205,425,151,9])for(let a=-2;a<3;a++)for(let b=-2;b<3;b++){const j=clamp(Q(i)+b|0,0,h-1)*w+clamp(X(i)+a|0,0,w-1);mu+=U[j];mv+=V[j];my+=Y[j];c++}mu/=c;mv/=c;my/=c;
 const bU=box(U,w,h,fw*.015),bV=box(V,w,h,fw*.015),bY=box(Y,w,h,fw*.015);S=S.map((m,i)=>m&&m*Math.exp(-(((bU[i]-mu)/38)**2+((bV[i]-mv)/42)**2))*ss(.22,.5,bY[i]/my));
 const norm=(a,r)=>{const t=blur(a.map((v,i)=>v*(S[i]+.002)),w,h,r),q=blur(S.map(v=>v+.002),w,h,r);return t.map((v,i)=>v/q[i])};
 const dY=new Float32Array(n),dU=new Float32Array(n),dV=new Float32Array(n);
 if(f.spot){const B=norm(Y,fw*.05),VB=norm(V,fw*.05),UB=norm(U,fw*.05),a=s(f.spot),sm=box(Y,w,h,Math.max(1,fw*.006)),sv=box(V,w,h,Math.max(1,fw*.006));let t=new Float32Array(n);for(let i=0;i<n;i++)t[i]=Math.max(ss(3,11,B[i]-sm[i]),ss(3,9,sv[i]-VB[i]))*a;t=box(t,w,h,fw*.006);for(let i=0;i<n;i++){dY[i]+=(B[i]-Y[i])*t[i]*.9;dU[i]+=(UB[i]-U[i])*t[i]*.9;dV[i]+=(VB[i]-V[i])*t[i]*.9}}
 const cur=()=>Y.map((v,i)=>v+dY[i]);
 if(f.wrinkle){const y=cur(),B=norm(y,fw*.05),f2=draw((x,p,g)=>{for(const[i,r,v]of[[151,.3,1],[9,.16,1],[67,.2,.8],[297,.2,.8],[226,.17,1],[446,.17,1],[230,.15,1],[450,.15,1],[205,.17,1],[425,.17,1],[57,.13,1],[287,.13,1]])g(X(i),Q(i),r,v)});for(let i=0;i<n;i++)dY[i]+=Math.max(0,B[i]-y[i])*s(f.wrinkle)*(.35+.6*f2[i])}
 if(f.lift){const y=cur(),A=norm(y,fw*.2),B=norm(y,fw*.03),m=draw((x,p,g)=>{for(const[i,r]of[[230,.15],[450,.15],[205,.17],[425,.17],[57,.13],[287,.13]])g(X(i),Q(i),r,1)});for(let i=0;i<n;i++)dY[i]+=Math.max(0,A[i]-B[i])*m[i]*s(f.lift)*.8}
 if(f.smooth){const y=cur(),r=fw*.035,mI=box(y,w,h,r),v=box(y.map(q=>q*q),w,h,r),A=new Float32Array(n),B=new Float32Array(n);for(let i=0;i<n;i++){const z=Math.max(0,v[i]-mI[i]**2);A[i]=z/(z+90);B[i]=mI[i]*(1-A[i])}const a=box(A,w,h,r),b=box(B,w,h,r);for(let i=0;i<n;i++)dY[i]+=(a[i]*y[i]+b[i]-y[i])*s(f.smooth)*.85}
 if(f.even){const A=norm(U,fw*.16),B=norm(V,fw*.16);for(let i=0;i<n;i++){dU[i]+=(A[i]-U[i])*s(f.even)*.75;dV[i]+=(B[i]-V[i])*s(f.even)*.75;dY[i]+=5*s(f.even)}}
 for(let i=0;i<n;i++){dY[i]*=S[i];dU[i]*=S[i];dV[i]*=S[i]}
 if(f.blush){const m=draw((x,p,g)=>{g(X(50),Q(50),.2,1);g(X(280),Q(280),.2,1)});for(let i=0;i<n;i++){const t=m[i]*S[i]*s(f.blush);dV[i]+=t*24;dU[i]+=t*3;dY[i]-=t*5}}
 if(f.lip){const m=blur(draw((x,p)=>{p(LIPO,'#fff');p(LIPI,'#000')}),w,h,fw*.008);for(let i=0;i<n;i++){const t=m[i]*s(f.lip)*.7,y=Y[i];dV[i]+=(y*.5+18-V[i])*t;dU[i]+=(-y*.24-5-U[i])*t;dY[i]-=y*.1*t}}
 const p=im.data,E=new Float32Array(n*3);for(let i=0;i<n;i++){const r=dY[i]+dV[i],b=dY[i]+dU[i],g=dY[i]-(.299*dV[i]+.114*dU[i])/.587;E[i*3]=r;E[i*3+1]=g;E[i*3+2]=b}
 for(let y=0;y<ch;y++){const v=clamp((y+.5)*ky-.5,0,h-1.001),b=v|0,g=v-b;for(let x=0;x<cw;x++){const u=clamp((x+.5)*kx-.5,0,w-1.001),a=u|0,e=u-a,j=(b*w+a)*3,o=((y+y0)*W+x+x0)*4,q=w*3;for(let z=0;z<3;z++)p[o+z]+=(E[j+z]*(1-e)+E[j+3+z]*e)*(1-g)+(E[j+q+z]*(1-e)+E[j+q+3+z]*e)*g+.5}}}
/* 臉型：在位移圖上推一點點，方向跟著臉的角度 */
function shape(M,GL,fs,fb){if(!fs||!fb)return;fs.forEach((F,i)=>{const f=fb[i];if(!any(f,SHAPE))return;const P=j=>[F.lm[j*2]*GL,F.lm[j*2+1]*GL],[ax,ay]=P(10),[bx,by]=P(152),fh=Math.hypot(ax-bx,ay-by),fw=dist(F.lm,234,454)*GL,ux=(ax-bx)/fh,uy=(ay-by)/fh,rx=-uy,ry=ux,q=k=>f[k]/100;
 const add=(x,y,r,vx,vy,sc)=>{r=Math.max(r,1.5);const x0=Math.max(0,Math.floor(x-r)),x1=Math.min(M.w-1,Math.ceil(x+r)),y0=Math.max(0,Math.floor(y-r)),y1=Math.min(M.h-1,Math.ceil(y+r));if(x1<x0||y1<y0)return;for(let b=y0;b<=y1;b++)for(let a=x0;a<=x1;a++){const d=((a-x)**2+(b-y)**2)/(r*r);if(d>=1)continue;const t=(1-d)**2,j=b*M.w+a;M.dx[j]-=sc?(a-x)*sc*t:vx*t;M.dy[j]-=sc?(b-y)*sc*t:vy*t}const B=M.box;M.box=B?[Math.min(B[0],x0),Math.min(B[1],y0),Math.max(B[2],x1),Math.max(B[3],y1)]:[x0,y0,x1,y1]};
 const side=(x,y)=>Math.sign((bx-x)*rx+(by-y)*ry)||1;
 if(f.slim)for(const[j,a]of[[58,.6],[172,1],[136,1],[150,.7],[288,.6],[397,1],[365,1],[379,.7]]){const[x,y]=P(j),t=side(x,y)*a*q('slim')*.034*fw;add(x,y,fw*.3,rx*t,ry*t)}
 if(f.chin)for(const[j,o]of[[152,.1],[176,.07],[400,.07],[150,.05],[379,.05]]){const[x,y]=P(j),t=q('chin')*.03*fh;add(x-ux*o*fh,y-uy*o*fh,fw*.24,ux*t,uy*t)}
 if(f.eye)for(const e of EYES){let x=0,y=0;for(const j of e){const p=P(j);x+=p[0]/16;y+=p[1]/16}add(x,y,fw*.2,0,0,q('eye')*.2)}
 if(f.nose)for(const j of[48,278,64,294]){const[x,y]=P(j),t=side(x,y)*q('nose')*.018*fw;add(x,y,fw*.12,rx*t,ry*t)}
 if(f.smile)for(const j of[61,291]){const[x,y]=P(j),t=side(x,y);add(x,y,fw*.14,(ux*.028-rx*t*.012)*fw*q('smile'),(uy*.028-ry*t*.012)*fw*q('smile'))}
 if(f.lift)for(const[j,a]of[[50,1],[280,1],[207,.8],[427,.8],[172,.6],[397,.6]]){const[x,y]=P(j),t=a*q('lift')*.016*fh;add(x,y,fw*.24,ux*t,uy*t)}})}

/* ---------- 清晰度與相似度 ---------- */
function sharp(src,fs){const W=src.naturalWidth||src.width,H=src.naturalHeight||src.height,k=Math.min(1,1000/Math.max(W,H)),w=Math.round(W*k),h=Math.round(H*k),c=mk(w,h),x=cx(c);x.imageSmoothingQuality='high';x.drawImage(src,0,0,w,h);const d=x.getImageData(0,0,w,h).data,Y=new Float32Array(w*h);for(let i=0;i<Y.length;i++)Y[i]=.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];const v=[],T=40;
 for(let b=1;b+T<h;b+=T)for(let a=1;a+T<w;a+=T){let s=0,m=0,m2=0;for(let y=b;y<b+T;y++)for(let X=a;X<a+T;X++){const i=y*w+X,e=4*Y[i]-Y[i-1]-Y[i+1]-Y[i-w]-Y[i+w];s+=e*e;m+=Y[i];m2+=Y[i]*Y[i]}const n=T*T,sd=Math.sqrt(Math.max(0,m2/n-(m/n)**2));if(sd>8)v.push(Math.sqrt(s/n)/sd)}
 v.sort((a,b)=>b-a);return v.length>5?v[v.length*.1|0]:1}
function hash(src){const c=mk(17,16),x=cx(c);x.imageSmoothingQuality='high';x.drawImage(src,0,0,17,16);const d=x.getImageData(0,0,17,16).data,b=[],col=[];const g=i=>.299*d[i*4]+.587*d[i*4+1]+.114*d[i*4+2];for(let y=0;y<16;y++)for(let X=0;X<16;X++)b.push(g(y*17+X)>g(y*17+X+1)?1:0);for(let y=0;y<4;y++)for(let X=0;X<4;X++)for(let z=0;z<3;z++)col.push(d[(y*4*17+X*4)*4+z]);return{b,col}}
const alike=(a,b)=>{let n=0,c=0;a.b.forEach((v,i)=>n+=v!==b.b[i]);a.col.forEach((v,i)=>c+=Math.abs(v-b.col[i]));return n<=52&&c/a.col.length<22};
return{engine,session,faces,beautify,shape,sharp,hash,alike,fresh,any,SKIN,SHAPE}})();
