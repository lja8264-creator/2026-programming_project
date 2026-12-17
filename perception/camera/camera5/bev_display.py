"""Metric BEV views: use equal horizontal and forward metres per pixel.

Only presentation changes. Curve coefficients remain in the original processing
grid, and camera calibration / observed support are not modified.
"""
import cv2
import numpy as np


def camera5_road_visibility(shape,camera):
    """Display-only mask for the fixed Camera-5 bonnet in this Ioniq mount.

    The captured 1080p stream's bonnet starts at about 0.824 of image height.
    Leave a small margin: its pixels cannot be projected onto the road plane.
    This does not change detection ROI, camera intrinsics, or path geometry.
    """
    height,width=shape[:2]
    # Express the cutoff as a camera ray, not a percentage of every image:
    # 640x480 and 1920x1080 have different vertical fields of view.
    ray=(.81*1080.-540.)/960.
    cutoff=(camera.intrinsic[1,2]+ray*camera.intrinsic[1,1])*height/camera.height
    visible=np.zeros((height,width),np.uint8)
    visible[:int(np.clip(cutoff,0,height))]=255
    return visible


def viewport(projection,shape,near,far,pixels_per_m):
    height,width=shape
    if not projection.near<=near<far<=projection.far or pixels_per_m<=0:
        raise ValueError('Invalid BEV viewport')
    out_width=round(projection.width*pixels_per_m)+1
    out_height=round((far-near)*pixels_per_m)+1
    sx=(out_width-1)/(width-1)
    sy=(out_height-1)/(height-1)*(projection.far-projection.near)/(far-near)
    offset=(out_height-1)*(far-projection.far)/(far-near)
    transform=np.array([[sx,0.,0.],[0.,sy,offset],[0.,0.,1.]])
    return transform,(out_width,out_height)


def curve_pixels(fit,height,width,transform):
    if fit is None:return None
    coefficients,low,high=fit
    # Stay inside measured support; never extend a line to fill the far panel.
    rows=np.linspace(low,high,max(40,int(high-low+1)))
    cols=np.polyval(coefficients,rows/(height-1))
    source=np.column_stack((cols,rows)).astype(np.float32)
    return cv2.perspectiveTransform(source[None],transform)[0]


def metric_panel(detector,near,far,pixels_per_m,*,masks=False,windows=False):
    frame=detector.last_source;height,width=frame.shape[:2];p=detector.projection
    transform,size=viewport(p,(height,width),near,far,pixels_per_m)
    if masks or windows:
        # Left debug panel: filtered mask. Right: actual sliding-window
        # bounds/assigned pixels. They must not be substituted for each other.
        offset=width if windows else 0
        source=detector.last_debug[40:,offset:offset+width]
        image=cv2.warpPerspective(source,transform,size,flags=cv2.INTER_NEAREST)
        if windows:
            # Preserve thin real window outlines when the HD debug image is
            # reduced for display. Never change the detector's own debug data.
            outlines=np.all(source==[0,200,0],axis=2).astype(np.uint8)*255
            outlines=cv2.dilate(outlines,np.ones((3,3),np.uint8))
            outlines=cv2.warpPerspective(outlines,transform,size,flags=cv2.INTER_NEAREST)
            image[outlines>0]=(0,200,0)
    else:
        # Warp the source image directly, avoiding a second enlargement of the
        # old 640x480 BEV. This does not manufacture far-image details.
        image=cv2.warpPerspective(frame,transform@p.matrix,size,flags=cv2.INTER_LINEAR)
        visible=cv2.warpPerspective(np.full((height,width),255,np.uint8),transform@p.matrix,size,
                                    flags=cv2.INTER_NEAREST)
        image[visible==0]=(25,25,25)
    out_width,out_height=size
    for fit,color in [(detector.last_fits[0],(90,90,255)),(detector.last_fits[1],(255,170,40)),
                       (detector.center,(0,230,0))]:
        points=curve_pixels(fit,height,width,transform)
        if points is not None and len(points)>1:
            cv2.polylines(image,[np.rint(points).astype(np.int32)],False,color,2,cv2.LINE_AA)
    source_visible=getattr(detector,'display_source_visibility',None)
    if source_visible is not None:
        if source_visible.shape!=(height,width):raise ValueError('Display visibility shape mismatch')
        observed=cv2.warpPerspective(source_visible,transform@p.matrix,size,flags=cv2.INTER_NEAREST)
        # Mask AFTER drawing so fitted lines cannot paint over the bonnet's
        # hidden ground. Keep metric scale and the real road warp unchanged.
        image[observed==0]=(25,25,25)
        if not observed[-min(45,out_height):].any():
            text='NOT VISIBLE: VEHICLE BODY / CAMERA FOV'
            font=cv2.FONT_HERSHEY_SIMPLEX;scale=.32
            text_width=cv2.getTextSize(text,font,scale,1)[0][0]
            cv2.putText(image,text,(max(4,(out_width-text_width)//2),out_height-14),
                font,scale,(150,150,150),1,cv2.LINE_AA)
    # Headers are outside the mapped image, so text never alters its geometry.
    header=36;margin=44
    panel=cv2.copyMakeBorder(image,header,0,margin,0,cv2.BORDER_CONSTANT,value=(25,25,25))
    cv2.putText(panel,f'{near:g}-{far:g} m',(margin,24),
                cv2.FONT_HERSHEY_SIMPLEX,.48,(235,235,235),1,cv2.LINE_AA)
    # Distance marks stay in the outer gutter; the road image has no grid.
    step=1 if far-near<=5 else 5
    for distance in range(step,int(np.floor(far))+1,step):
        if distance<near:continue
        row=header+round((far-distance)/(far-near)*(out_height-1))
        cv2.line(panel,(margin-6,row),(margin-1,row),(100,100,100),1,cv2.LINE_AA)
        cv2.putText(panel,f'{distance}m',(3,max(header+12,min(panel.shape[0]-3,row+4))),
                    cv2.FONT_HERSHEY_SIMPLEX,.35,(170,170,170),1,cv2.LINE_AA)
    return panel


def comparison_view(detector,*,masks=False,windows=False):
    p=detector.projection
    near_far=min(5.,p.far)
    if near_far<=p.near:near_far=p.far
    # Near view has the old physical extent and a readable close zoom. The
    # complete 15m view stays narrow and tall instead of being squashed wide.
    near=metric_panel(detector,p.near,near_far,90.,masks=masks,windows=windows)
    far_scale=min(40.,680./(p.far-p.near))
    far=metric_panel(detector,p.near,p.far,far_scale,masks=masks,windows=windows)
    height=max(near.shape[0],far.shape[0])+55
    width=near.shape[1]+far.shape[1]+36
    canvas=np.full((height,width,3),25,np.uint8)
    canvas[45:45+near.shape[0],12:12+near.shape[1]]=near
    x=24+near.shape[1];canvas[45:45+far.shape[0],x:x+far.shape[1]]=far
    title=(f'CAMERA {getattr(p,"camera_id",1)} | SLIDING WINDOWS'if windows else
        'FILTERED LANE MASKS'if masks else f'CAMERA {getattr(p,"camera_id",1)} | NEAR + FAR BIRD EYE VIEW')
    cv2.putText(canvas,title,(12,27),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),1,cv2.LINE_AA)
    return canvas
