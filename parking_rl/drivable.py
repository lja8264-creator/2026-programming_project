"""Optional exact union-of-polygons envelope for full parking maneuvers."""
import math
import numpy as np


class DrivableRegion:
    def __init__(self,config,bay):
        try:import shapely
        except ImportError as error:
            raise RuntimeError("Full maneuvers require: pip install -e './rear_parking[maneuver]'") from error
        self.shapely=shapely;self.margin=float(config['simulation'].get('drivable_margin_m',.02))
        if not math.isfinite(self.margin) or self.margin<0:raise ValueError('Invalid drivable margin')
        points=[*config['layout'].get('aisle_polygons',[]),bay['polygon']]
        if len(points)<2:raise ValueError('Need configured aisles and target polygon')
        polygons=[shapely.Polygon(p) for p in points]
        if any(p.is_empty or not p.is_valid for p in polygons):raise ValueError('Invalid configured drivable polygon')
        self.region=shapely.union_all(polygons)
        self.forbidden_bays=[]
        if config['simulation'].get('exclude_other_bays',False):
            from shapely.geometry import shape
            self.forbidden_bays=[(b['id'],shapely.Polygon(b['polygon']))
                for b in config['layout']['bays'] if b['id']!=bay['id']]
            self.forbidden_bays.extend((item['id'],shape(item['geometry']))
                for item in config['layout'].get('forbidden_regions',[]))
            if self.forbidden_bays:
                # A surveyed aisle may overlap a neighbour's entrance. Its
                # union must never silently make that neighbour traversable.
                self.region=self.region.difference(shapely.union_all([p for _,p in self.forbidden_bays]))
        if self.region.is_empty or not self.region.is_valid:raise ValueError('Invalid allowed maneuver region')
        shapely.prepare(self.region)
        segments=[]
        for part in shapely.get_parts(self.region):
            for ring in [part.exterior,*part.interiors]:
                coordinates=np.asarray(ring.coords)
                segments.extend([[a,b] for a,b in zip(coordinates,coordinates[1:]) if np.linalg.norm(b-a)>1e-10])
        self.segments=np.asarray(segments,float)

    def covers_many(self,bodies,padding=0.,*,margin=None):
        s=self.shapely;polygons=s.polygons(np.asarray(bodies,float))
        radius=(self.margin if margin is None else margin)+padding
        if not math.isfinite(radius) or radius<0:raise ValueError('Invalid drivable expansion')
        if radius:
            # Circumscribe the Euclidean movement disk, compensating for the
            # polygonal approximation of round buffers (8 segments/quadrant).
            polygons=s.buffer(polygons,radius/math.cos(math.pi/32),quad_segs=8)
        return np.asarray(s.covers(self.region,polygons),bool)

    def covers(self,body,padding=0.,*,margin=None):
        return bool(self.covers_many(np.asarray(body)[None],padding,margin=margin)[0])

    def clearance(self,body):
        """Actual body-to-boundary distance in metres; zero when outside."""
        polygon=self.shapely.Polygon(body)
        return float(polygon.distance(self.region.boundary)) if self.shapely.covers(self.region,polygon) else 0.

    def forbidden_hits(self,body,padding=0.):
        s=self.shapely;polygon=s.Polygon(body)
        if self.margin+padding:polygon=polygon.buffer(self.margin+padding)
        return [key for key,region in self.forbidden_bays if polygon.intersects(region)]
