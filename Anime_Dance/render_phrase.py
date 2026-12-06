"""Continuity test using a single chronological cel sequence and tracked root motion."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from render_2d_cels import extract_cells

CUES = np.asarray([16.90,17.05,17.18,17.30,17.42,17.55,17.68,17.82,17.95,
                   18.07,18.17,18.25,18.33,18.42,18.50,18.58,18.67,18.75,
                   18.86,18.98,19.08,19.18,19.35,20.56])
START, STOP, FPS = 16.90, 20.60, 60
BODY = (640,720)
x_grid,y_grid=np.meshgrid(np.arange(BODY[0],dtype=np.float32),
                         np.arange(BODY[1],dtype=np.float32))


def head_height(cel):
    a=np.asarray(cel.getchannel("A"))>180
    h,_=a.shape
    _,xx=np.nonzero(a[int(.35*h):int(.53*h)])
    x=float(np.median(xx))
    r=round(.09*h)
    hits=np.flatnonzero(a[:round(.35*h),max(0,round(x)-r):round(x)+r].sum(1)>5)
    return x,h-int(hits[0]) if len(hits) else h


def artwork(images, scale):
    measure=[head_height(im) for im in images]
    for im,(x,_) in zip(images,measure):
        im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
        canvas=Image.new("RGBA",BODY)
        canvas.alpha_composite(im,(round(BODY[0]/2-x*scale),655-im.height))
        pixels=np.asarray(canvas)
        # Premultiply before warping so edges never pick up transparent RGB.
        prem=pixels.astype(np.float32)
        prem[:,:,:3]*=prem[:,:,3:4]/255
        yield prem


def gray(rgba):
    rgb=rgba[:,:,:3]+242*(1-rgba[:,:,3:4]/255)
    return cv2.cvtColor(np.clip(rgb,0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY)


def bounded_flow(dis, left, right):
    a,b=gray(left),gray(right)
    forward=dis.calc(a,b,None)
    backward=dis.calc(b,a,None)
    result=[]
    for vector,reverse in ((forward,backward),(backward,forward)):
        mapped=cv2.remap(reverse,x_grid+vector[:,:,0],y_grid+vector[:,:,1],
                         cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        error=np.linalg.norm(vector+mapped,axis=2)
        amount=np.clip(1-error/38,.15,1)
        distance=np.linalg.norm(vector,axis=2)
        amount*=np.minimum(1,56/np.maximum(1,distance))
        result.append((vector*amount[:,:,None]).astype(np.float32))
    return result


def pose_at(left,right,flow,ratio):
    # Each frame samples only one drawing, so it cannot overlay two silhouettes.
    source, vector, fraction = (left,flow[0],ratio) if ratio < .5 else (right,flow[1],1-ratio)
    return cv2.remap(source,x_grid-vector[:,:,0]*fraction,y_grid-vector[:,:,1]*fraction,
                     cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)


def movement(path,times):
    rows=json.loads(path.read_text(encoding="utf-8"))["frames"]
    x=np.asarray([(r["pixels_normalized"][23][0]+r["pixels_normalized"][24][0])/2 for r in rows])
    x=cv2.GaussianBlur(x.reshape(1,-1),(13,1),2.4)[0]
    source_times=[r["seconds"] for r in rows]
    offsets=np.interp(times,source_times,x)
    return np.clip((offsets-offsets[0])*400,-125,125)


def render_full(cel, shift):
    stage=Image.new("RGB",(1280,720),"#f3eade")
    ImageDraw.Draw(stage).rectangle((0,620,1280,720),fill="#e9ddce")
    shadow=Image.new("RGBA",(240,90))
    ImageDraw.Draw(shadow).ellipse((30,30,210,51),fill=(87,59,50,58))
    shadow=shadow.filter(ImageFilter.GaussianBlur(8))
    stage.paste(shadow,(520+shift,616),shadow.getchannel("A"))
    x=(1280-BODY[0])//2+shift
    rgb=np.array(stage)
    patch=rgb[:,x:x+BODY[0]]
    patch[:]=np.clip(cel[:,:,:3]+patch*(1-cel[:,:,3:4]/255),0,255).astype(np.uint8)
    return rgb


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("sheet","poses","audio","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--hip-cels", type=Path)
    args=parser.parse_args()
    originals=[im for im,_ in extract_cells(args.sheet,rows=4)]
    scale=550/median(head_height(im)[1] for im in originals)
    cues=CUES
    frames=list(artwork(originals, scale))
    if args.hip_cels:
        final=[im for im,_ in extract_cells(args.hip_cels)]
        cues=np.concatenate((CUES[:22], np.linspace(19.35,20.56,len(final))))
        anchor_height=head_height(originals[22])[1]*scale
        final_scale=anchor_height/median(head_height(im)[1] for im in final)
        frames=frames[:22]+list(artwork(final, final_scale))
    if len(frames)!=len(cues):
        raise ValueError("Each source cue needs one illustration")
    times=START+np.arange(round((STOP-START)*FPS))/FPS
    shifts=movement(args.poses,times)
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    cmd=["ffmpeg","-v","error","-y","-f","rawvideo","-pixel_format","rgb24","-video_size","1280x720",
         "-framerate",str(FPS),"-i","pipe:0","-ss",str(START),"-i",str(args.audio),"-map","0:v:0",
         "-map","1:a:0","-t",str(len(times)/FPS),"-vf","scale=1920:1080:flags=lanczos","-c:v",
         "libx264","-crf","15","-preset","fast","-pix_fmt","yuv420p","-c:a","aac",
         "-movflags","+faststart",str(args.output)]
    idx=-1
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as pipe:
        for t,shift in zip(times,shifts):
            k=min(len(frames)-2,max(0,np.searchsorted(cues,t,side="right")-1))
            if idx!=k:
                idx=k
                flow=bounded_flow(dis,frames[k],frames[k+1])
            ratio=float(np.clip((t-cues[k])/(cues[k+1]-cues[k]),0,1))
            cel=pose_at(frames[k],frames[k+1],flow,ratio)
            pipe.stdin.write(render_full(cel,round(shift)).tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise SystemExit("Encoding failed")


if __name__=="__main__":
    main()
