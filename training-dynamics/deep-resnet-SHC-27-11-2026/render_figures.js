function render(data) {
 const A="0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz-_", ink="#242b36", muted="#5b6573",grid="#e1e6eb", colors=["#2474ac","#d17b26","#8f5d9f","#27856e"];
 let out=[];
 const rect=(x,y,w,h,fill,stroke="none")=>`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${fill}" stroke="${stroke}"/>`;
 const line=(x,y,X,Y,color=grid,width=1,dash="")=>`<line x1="${x}" y1="${y}" x2="${X}" y2="${Y}" stroke="${color}" stroke-width="${width}"${dash?` stroke-dasharray="${dash}"`:""}/>`;
 const text=(x,y,s,opts={})=>`<text x="${x}" y="${y}" fill="${opts.color||ink}" font-size="${opts.size||12}" text-anchor="${opts.anchor||"middle"}" font-weight="${opts.bold?600:400}"${opts.rotate?` transform="rotate(${opts.rotate} ${x} ${y})"`:""}>${s}</text>`;
 const start=(w,h,title,sub)=>{out=[`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}" role="img" font-family="Arial, sans-serif"><title>${title}</title>`,rect(0,0,w,h,"#ffffff"),text(w/2,23,title,{size:17,bold:true}),text(w/2,42,sub,{size:11,color:muted})];};
 const end=()=>out.join("")+"</svg>";
 const X=(p,v)=>p.x+(v-p.xr[0])/(p.xr[1]-p.xr[0])*p.w;
 const Y=(p,v)=>p.y+p.h-(v-p.yr[0])/(p.yr[1]-p.yr[0])*p.h;
 const sup=n=>"10"+String(n).split("").map(c=>({"-":"⁻","0":"⁰","1":"¹","2":"²","3":"³","4":"⁴","5":"⁵","6":"⁶","7":"⁷","8":"⁸","9":"⁹"}[c])).join("");
 function axes(p,title,yt,xt,ylabel,xlabel,log=false,heat=false){
  out.push(text(p.x+p.w/2,p.y-12,title,{size:13,bold:true}));
  if(!heat) for(const v of yt)out.push(line(p.x,Y(p,v),p.x+p.w,Y(p,v)));
  if(!heat) for(const v of xt)out.push(line(X(p,v),p.y,X(p,v),p.y+p.h));
  out.push(rect(p.x,p.y,p.w,p.h,"none","#a6aeb8"));
  for(const v of xt)out.push(text(X(p,v),p.y+p.h+15,String(v),{size:11,color:muted}));
  for(const v of yt)out.push(text(p.x-7,Y(p,v)+4,log?sup(v):String(v),{size:11,anchor:"end",color:muted}));
  if(ylabel)out.push(text(p.x-43,p.y+p.h/2,ylabel,{size:12,rotate:-90}));
  if(xlabel)out.push(text(p.x+p.w/2,p.y+p.h+34,xlabel,{size:12}));
 }
 function path(p,s,c,w=2,dash=""){
  if(s.length%4)throw Error("invalid curve length");
  let a=[];
  for(let i=0;i<s.length;i+=4){
   const x=A.indexOf(s[i])*64+A.indexOf(s[i+1]),y=A.indexOf(s[i+2])*64+A.indexOf(s[i+3]);
   if(x<0||x>1000||y<0||y>1000)throw Error("invalid curve coordinate");
   a.push(`${i?"L":"M"}${(p.x+p.w*x/1000).toFixed(2)},${(p.y+p.h*(1-y/1000)).toFixed(2)}`);
  }
  out.push(`<path d="${a.join(" ")}" fill="none" stroke="${c}" stroke-width="${w}" stroke-linejoin="round" stroke-linecap="round"${dash?` stroke-dasharray="${dash}"`:""}/>`);
 }
 function legend(x,y,c,label,dash=""){out.push(line(x,y-4,x+23,y-4,c,2.2,dash),text(x+29,y,label,{size:12,anchor:"start"}));}
 const P=(x,y,w,h,xr,yr)=>({x,y,w,h,xr,yr});
 const figs={};const i=data.init;
 start(1000,372,"Initialization dependence","Crescents · Adam, η = 0.00025 · 64 layers × 64 units · seed 0");
 let p=P(76,76,402,220,i.xlim,i.mse_ylim),q=P(580,76,396,220,i.xlim,i.shc_ylim);
 axes(p,"Training loss",[-4,-3,-2,-1,0],[0,400,800,1200,1600],"MSE","Scaled training time τ",true);
 axes(q,"Spectral heat capacity",[-16,-13,-10,-7,-4],[0,400,800,1200,1600],"SHC / Var(τ)²","Scaled training time τ",true);
 out.push(line(p.x,Y(p,Math.log10(.4330991125570493)),p.x+p.w,Y(p,Math.log10(.4330991125570493)),muted,1.2,"4 4"));
 for(let j=0;j<i.curves.length;j++){path(p,i.curves[j].mse,colors[j]);path(q,i.curves[j].shc,colors[j]);legend(155+j*185,355,colors[j],"σ = "+Number(i.curves[j].sigma.toPrecision(3)));}
 figs["figures/init_sweep.svg"]=end();
 const s=data.sep;
 const gapPalette=["#992e3b","#b54b50","#ce6960","#e28570","#eda58d","#f2c3ac","#f6ddd0","#f6efea","#ebf1f5","#cfe0ee","#b0cfe3","#88b6d4","#619cc2","#3f81ae","#256493","#174775"];
 const affinePalette=["#fff2ac","#fae28e","#ead572","#d0ce70","#b6c779","#98bb87","#7ca995","#6597a1","#5484a9","#4b6fa7","#4e5b9a","#4f488d","#4f3781","#4a2972","#401e61","#34134f"];
 function heat(p,h,palette){
  if(h.rows.length!==h.ny)throw Error("invalid heatmap rows");
  h.rows.forEach((row,j)=>{let k=0;for(let a=0;a<row.length;a+=2){const c=A.indexOf(row[a]),n=A.indexOf(row[a+1]);if(n<1||c<0||c>=palette.length)throw Error("invalid heatmap run");out.push(rect((p.x+k*p.w/h.nx).toFixed(2),(p.y+j*p.h/h.ny).toFixed(2),(n*p.w/h.nx+.08).toFixed(2),(p.h/h.ny+.08).toFixed(2),palette[c]));k+=n;}if(k!==h.nx)throw Error("heatmap row width "+k);});
 }
 function colorbar(p,palette,min,max){let x=p.x+p.w+7;for(let k=0;k<palette.length;k++)out.push(rect(x,p.y+p.h-(k+1)*p.h/palette.length,9,p.h/palette.length+.1,palette[k]));for(const v of [min,(min+max)/2,max])out.push(text(x+13,p.y+p.h-(v-min)/(max-min)*p.h+4,String(Number(v.toFixed(2))),{anchor:"start",size:10,color:muted}));}
 start(1015,340,"What changes at the transition?","Standard initialization · Adam, η = 0.00025 · dashed line: SHC maximum");
 p=P(72,76,233,209,s.xlim,s.ylim);q=P(375,76,237,209,s.xlim,[0,1]);let r=P(715,76,237,209,s.xlim,[0,1]);
 axes(p,"Spectral heat capacity",[-15,-12,-9,-6,-3],[0,100,200,300,400],"SHC / Var(τ)²","",true);
 path(p,s.shc,"#2474ac",2.4);
 heat(q,s.gap,gapPalette);axes(q,"Signed class gap",[0,.25,.5,.75,1],[0,100,200,300,400],"Network depth","",false,true);colorbar(q,gapPalette,-2,2);
 heat(r,s.affine,affinePalette);axes(r,"Downstream affine-fit error",[0,.25,.5,.75,1],[0,100,200,300,400],"Network depth","",false,true);colorbar(r,affinePalette,0,.6);
 path(q,s.boundary,ink,1.7);path(r,s.boundary,"#ffffff",1.7);
 for(const a of [p,q,r])out.push(line(X(a,s.peak),a.y,X(a,s.peak),a.y+a.h,ink,1.3,"4 3"));
 out.push(text(507,326,"Scaled training time τ",{size:12}));figs["figures/adam_transition.svg"]=end();
 const f=data.fit;
 start(1000,372,"Generalized Saxe peak model","Adam, standard initialization · one fit on the linear scale; same curve extrapolated in log space");
 p=P(76,76,402,220,f.linear_xlim,[0,1.04]);q=P(580,76,396,220,f.log_xlim,[-12,.2]);
 axes(p,"Normalized SHC",[0,.25,.5,.75,1],[140,160,180,200,220,240],"SHC / peak SHC","Scaled training time τ");
 out.push(rect(X(q,f.fit_interval[0]),q.y,X(q,f.fit_interval[1])-X(q,f.fit_interval[0]),q.h,"#f1f3f5"));
 axes(q,"Logarithmic tail",[-12,-9,-6,-3,0],[150,200,250,300,350,400],"SHC / peak SHC","Scaled training time τ",true);
 for(const [a,curves] of [[p,f.linear],[q,f.log]]){path(a,curves[0],ink,2.4);path(a,curves[1],"#d17b26",2.2,"6 4");}
 legend(240,354,ink,"Measured SHC");legend(410,354,"#d17b26",`Generalized Saxe (α = ${f.alpha.toFixed(2)})`,"6 4");
 figs["figures/saxe_peak_and_tail.svg"]=end();return figs;
}
if (require.main === module) {
  const fs = require('fs'), path = require('path');
  const root = __dirname;
  const data = JSON.parse(fs.readFileSync(path.join(root, 'results/plot_data.json'), 'utf8'));
  for (const [name, svg] of Object.entries(render(data))) { const target=path.join(root,name); fs.mkdirSync(path.dirname(target),{recursive:true}); fs.writeFileSync(target,svg+'\n'); }
}
