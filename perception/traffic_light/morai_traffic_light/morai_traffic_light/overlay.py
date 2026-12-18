"""Draw six-class traffic-light observations in BGR pixels; no driving policy."""
import math
import cv2

NAMES=('red','yellow','green','left_only','left_and_green','red_yellow')
COLORS=((30,30,255),(0,230,255),(30,220,30),(255,220,0),(80,220,30),(0,120,255))


def draw_detections(frame,detections):
    output=frame.copy();h,w=output.shape[:2]
    for item in detections:
        cls=item['class_id'];confidence=item['confidence'];box=item['xyxy']
        if type(cls) is not int or not 0<=cls<len(NAMES):raise ValueError('Unknown traffic-light class')
        if len(box)!=4 or not all(math.isfinite(float(x)) for x in (*box,confidence)) or not 0<=confidence<=1:
            raise ValueError('Invalid detection')
        x1,y1,x2,y2=map(float,box)
        if x2<=x1 or y2<=y1:raise ValueError('Invalid detection bounds')
        x1,x2=[max(0,min(w-1,int(x)))for x in (x1,x2)]
        y1,y2=[max(0,min(h-1,int(y)))for y in (y1,y2)]
        color=COLORS[cls];cv2.rectangle(output,(x1,y1),(x2,y2),color,2)
        text=f'{NAMES[cls]} {confidence:.2f}';position=(x1,max(18,y1-7))
        cv2.putText(output,text,position,cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),4,cv2.LINE_AA)
        cv2.putText(output,text,position,cv2.FONT_HERSHEY_SIMPLEX,.55,color,1,cv2.LINE_AA)
    return output
