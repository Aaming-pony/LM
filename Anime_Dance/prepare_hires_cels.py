"""Prepare and retain one full-resolution RGBA drawing per source cue."""
import argparse
import json
from pathlib import Path

from PIL import Image
from render_2d_cels import extract_cells
from render_anatomy_fixed import playlist
from render_phrase import head_height

REPAIRS = {i: Path('anatomy-fix') / f'cel-{i:03}.png'
           for i in (9, 83, 94, 122, 123, 131, 132)}
for i in (83,132):
    REPAIRS[i] = Path('anatomy-fix') / f'direction-{i:03}.png'


def prepare(folder, assemble):
    stamps, originals = playlist(Path('../full'))
    drawings = [im for path in sorted(Path('style-match/redraw').glob('[0-9][0-9].png'))
                for im,_ in extract_cells(path)]
    frames = []
    for i,(t,orig,draft) in enumerate(zip(stamps, originals, drawings[:len(originals)], strict=True)):
        name = f'cel-{i:03}.png'
        if not assemble:
            if i not in REPAIRS:
                draft.convert('RGB').save(folder/'input'/name)
            continue
        original, _, display_scale = orig
        target_height = head_height(original)[1] * display_scale
        if i in REPAIRS:
            cel,_ = next(extract_cells(REPAIRS[i],rows=1,columns=1))
            mode = 'native_single_cel'
        else:
            with Image.open(folder/'restored'/name) as src:
                enhanced = src.convert('RGB')
            dims = (draft.width*4,draft.height*4)
            if enhanced.size != dims:
                raise ValueError(f'Broken original dimensions for {name}')
            baseline = draft.convert('RGB').resize(dims,Image.Resampling.LANCZOS)
            # Keep the painted line geometry while retaining restored line contrast.
            cel = Image.blend(baseline, enhanced, .78)
            cel.putalpha(draft.getchannel('A').resize(dims,Image.Resampling.LANCZOS))
            mode = 'restored_4x'
        center, height = head_height(cel)
        anchor = 1024
        ground = 1600
        canvas = Image.new('RGBA',(2048,1728))
        left = round(anchor-center)
        top = ground-cel.height
        if left<0 or top<0 or left+cel.width>canvas.width:
            raise ValueError(f'Out of range on aligned source canvas: {name}, {cel.size}')
        canvas.alpha_composite(cel,(left,top))
        canvas.save(folder/'cels'/name,compress_level=2)
        frames.append({'file':name,'time':float(t),'center':float(center),
                       'figure_height':int(height),'display_scale':float(target_height/height),
                       'pixel_size':list(canvas.size),'source':mode,'ground_y':ground,
                       'art_box':[left,top,left+cel.width,ground]})
    if assemble:
        (folder/'frames.json').write_text(json.dumps(frames,indent=2),encoding='utf-8')
        print(f'Prepared {len(frames)} separate transparent full-resolution cels')
    else:
        print(f'Staged {len(originals)-len(REPAIRS)} low-resolution sources for local restoration')


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--assemble',action='store_true')
    args=parser.parse_args()
    prepare(args.folder,args.assemble)
