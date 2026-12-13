"""Metric geometry from mapped routes. Historical maps are proxies, not survey lines."""
from pathlib import Path
import re,json
from zipfile import ZipFile
from xml.etree import ElementTree as ET
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from field_fetch import ROOT,CACHE
from review_metrics import RACE_KEY

MAPS={
'f1':dict(melbourne='albert_park_circuit',bahrain='bahrain_international_circuit',shanghai='shanghai_international_circuit',
 baku='baku_city_circuit',catalunya='circuit_de_barcelona_catalunya',monaco='circuit_de_monaco',montreal='circuit_gilles_villeneuve',
 spielberg='red_bull_ring',silverstone='silverstone_circuit',hockenheimring='hockenheimring',hungaroring='hungaroring',
 monza='autodromo_nazionale_monza',sirius='sochi_autodrom',suzuka='suzuka_international_racing_course',
 austin='circuit_of_the_americas',interlagos='autodromo_jose_carlos_pace',mugello='autodromo_internazionale_del_mugello',
 nurburgring='nurburgring',portimao='algarve_international_circuit',imola='autodromo_internazionale_enzo_e_dino_ferrari',
 istanbul='istanbul_park',zandvoort='circuit_zandvoort',lusail='lusail_international_circuit',jeddah='jeddah_corniche_circuit',
 miami='miami_international_autodrome',**{'paul-ricard':'circuit_paul_ricard','spa-francorchamps':'circuit_de_spa_francorchamps',
 'marina-bay':'marina_bay_street_circuit','mexico-city':'autodromo_hermanos_rodriguez','yas-marina':'yas_marina_circuit',
 'las-vegas':'las_vegas_strip_circuit'}),
'formula_e':dict(diriyah='riyadh_street_circuit',marrakesh='circuit_international_automobile_moulay_el_hassan',
 santiago='parque_o_higgins_circuit',rome='circuito_cittadino_dell_eur',paris='paris_street_circuit',
 monaco='circuit_de_monaco',berlin='tempelhof_airport_street_circuit',bern='bern_street_circuit',
 london='excel_london_circuit',jakarta='jakarta_international_e_prix_circuit',seoul='seoul_street_circuit',
 hyderabad='hyderabad_street_circuit',portland='portland_international_raceway',tokyo='tokyo_street_circuit',
 **{'cape-town':'cape_town_street_circuit','hong-kong':'hong_kong_central_harbourfront_circuit'}),
'nascar':dict(zip('105 111 42 84 38 43 26 82 103 41 162 198 133 39 61 138 123 40 214 52 34 45 206'.split(),
 'daytona atlanta_motor_speedway las_vegas_motor_speedway phoenix_raceway auto_club_speedway texas_motor_speedway richmond_raceway talladega dover_motor_speedway kansas_speedway charlotte_motor_speedway pocono_raceway michigan_international_speedway chicagoland_speedway kentucky_speedway new_hampshire_motor_speedway indianapolis homestead_miami_speedway circuit_of_the_americas nashville_superspeedway road_america world_wide_technology_raceway iowa_speedway'.split(),strict=True))
}
OSM={'daytona':[11371365,352067004,352070311,352070309,352070316],
     'talladega':[8835825,426163860,426163859,532106116],
     'indianapolis':[297115178,588780307,992135043,588780271,1213055866,1213055864]}
PROFILE={'spa-francorchamps':'spa','austin':'cota','monaco':'monaco','monza':'monza',
         'zandvoort':'zandvoort','hungaroring':'hungaroring','silverstone':'silverstone','bahrain':'bahrain',
         'interlagos':'interlagos','suzuka':'suzuka','baku':'baku','yas-marina':'yas-marina',
         'imola':'imola','montreal':'montreal','las-vegas':'las-vegas','melbourne':'albert-park',
         'spielberg':'red-bull-ring','lusail':'lusail','shanghai':'shanghai','jeddah':'jeddah',
         '214':'cota','34':'road-america'}


def project(a):
    return (a[:,:2]-a[0,:2])*np.array([np.cos(np.radians(a[:,1].mean())),1])*111195


@lru_cache(None)
def geo(k):
    with ZipFile(CACHE/'opentrack.zip') as z:
        return json.loads(z.read('geojson/'+k+'.geojson'))


@lru_cache(None)
def mapline(k):
    if k in OSM:
        ways={f['properties'].get('osm_id'):np.array(f['geometry']['coordinates']) for f in geo(k)['features']
              if f['geometry']['type']=='LineString' and f['properties'].get('role')=='track'}
        lines=[ways[i] for i in OSM[k]]
        for a,b in zip(lines,lines[1:]+lines[:1]):
            np.testing.assert_allclose(a[-1,:2],b[0,:2])
        arr=np.vstack(lines)
        return project(arr),arr[:,2]
    with ZipFile(CACHE/'maps.zip') as z:
        [file]=[n for n in z.namelist() if n.endswith('/'+k+'.json')]
        a=np.array([[v['x'],v['y']] for v in json.loads(z.read(file))['points']])
    return a,None


def length(a):
    return np.linalg.norm(np.diff(a,axis=0),axis=1).sum()


def spans(mask,circle):
    if circle and (~mask).any():
        mask=np.roll(mask,-np.argmin(mask))
    return np.where(np.diff(np.r_[0,mask,0].astype(int))!=0)[0].reshape(-1,2)


def measure(xy,closed,threshold=4.):
    if closed:
        xy=np.vstack((xy,xy[0]))
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    n=int(round(s[-1]/5))
    if n<25:
        raise ValueError('short line')
    step=s[-1]/n
    t=np.arange(n+int(not closed))*step
    p=np.array([np.interp(t,s,v) for v in xy.T]).T
    p=gaussian_filter1d(p,10/step,axis=0,mode='wrap' if closed else 'nearest')
    direction=np.roll(p,-2,axis=0)-np.roll(p,2,axis=0)
    heading=np.arctan2(direction[:,1],direction[:,0])
    a=np.roll(heading,-3)-np.roll(heading,3)
    change=np.degrees(np.angle(np.exp(1j*a)))
    if not closed:
        change=change[5:-5]
    turns=0
    for sign in [1,-1]:
        signed=sign*change
        mask=signed>=threshold
        if closed and (~mask).any():
            shift=-np.argmin(mask)
            signed,mask=np.roll(signed,shift),np.roll(mask,shift)
        turns+=sum(signed[i:j].sum()/6>=25 for i,j in spans(mask,False))
    straight=max([0]+[j-i for i,j in spans(abs(change)<threshold,closed)])*step
    return s[-1],turns,straight


def samples(a,z):
    pos=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    grid=np.arange(0,pos[-1],10)
    return np.interp(grid,pos,z)


def heights(a,z):
    if z is None or not np.isfinite(z).all() or np.ptp(z)<.1:
        return np.nan,np.nan
    curve=samples(a,z)
    grades=np.abs(curve[10:]-curve[:-10])
    return np.ptp(curve),np.quantile(grades,.95)


def sector_grade(slug):
    # Use unrounded coordinates and never interpolate across sector boundaries.
    grades=[]
    for f in geo(slug)['features']:
        if f['properties'].get('kind')!='sector':
            continue
        paths=f['geometry']['coordinates']
        for path in paths if f['geometry']['type']=='MultiLineString' else [paths]:
            a=np.array(path)
            if a.shape[1]<3:
                continue
            part=samples(project(a),a[:,2])
            grades.extend(abs(part[10:]-part[:-10]))
    return np.quantile(grades,.95) if grades else np.nan


def stages(path):
    root=ET.parse(path)
    for p in root.findall('.//{*}Placemark'):
        name=p.findtext('{*}name','').strip()
        if not re.match(r'^(?:SS|ES|WP|PS)\s*\d',name,re.I):
            continue
        for line in p.findall('.//{*}LineString/{*}coordinates'):
            pts=np.array([list(map(float,(v+',0').split(',')[:3])) for v in line.text.split()])
            if len(pts)<10:
                continue
            xy=project(pts)
            if 500<=length(xy)<=85000 and np.linalg.norm(np.diff(xy,axis=0),axis=1).max()<1000:
                yield name,xy,pts[:,2]


def build():
    src=pd.read_csv('output/extension/sources.csv')
    routes=[]
    for r in src[src.season<2026].itertuples():
        s,y,n,k=r.series,r.season,r.round,r.circuit
        if s=='wrc':
            files=sorted(CACHE.glob(f'{y}-{n}*.xml'))
            files=[p for p in files if p.stem in (f'{y}-{n}',f'{y}-{n}-alt')]
            if not files:
                continue
            path=min(files,key=lambda p:len(p.name))
            lines=stages(path)
            ref=path.name
        else:
            ref=MAPS[s].get(k)
            if not ref or ref=='indianapolis':  # infield layout, not the Cup oval
                continue
            a,z=mapline(ref)
            total=length(a)
            if abs(total/(r.unit_km*1000)-1)>.06:
                continue
            lines=[('lap',a,z)]
        for label,xy,z in lines:
            distance,turns,straight=measure(xy,s!='wrc')
            _,tight,near=measure(xy,s!='wrc',3.)
            scale=1 if s=='wrc' else 1000*r.unit_km/distance
            dz,slope=heights(xy,z)
            alt_source=ref if np.isfinite(dz) else ''
            if (s in ('f1','nascar') and k in PROFILE) or (s=='formula_e' and k=='monaco'):
                info=geo(PROFILE[k])['properties']
                if info.get('lap_profile') and abs(info['lap_length_m']/(1000*r.unit_km)-1)<.05:
                    profile=np.array(info['lap_profile'])
                    dz=np.ptp(profile[:,2])
                    alt_source=PROFILE[k]
                    # Rounded coordinates in lap_profile do not resolve local gradient.
                    slope=sector_grade(alt_source)
            routes.append([s,y,n,k,ref,label,distance,scale,turns,straight*scale,tight,near*scale,dz,slope,alt_source])
    g=pd.DataFrame(routes,columns=RACE_KEY+['circuit','map','section','raw_m','scale','turns','straight_m',
                   'turns_3deg','straight_3deg_m','relief_m','grade100_p95_pct','height_source'])
    g['km']=g.raw_m*g.scale/1000
    g.to_csv(ROOT/'sections.csv',index=False)
    t=g.groupby(RACE_KEY).agg(sections=('km','size'),km=('km','sum'),bends=('turns','sum'),
              straight=('straight_m','max'),bends3=('turns_3deg','sum'),straight3=('straight_3deg_m','max'),
              relief=('relief_m','max'),grade=('grade100_p95_pct','median')).reset_index()
    t['density']=t.bends/t.km
    t['density3']=t.bends3/t.km
    t=t[(t.series!='wrc')|((t.sections>=4)&(t.km>=70))]
    t.to_csv(ROOT/'maps.csv',index=False)
    print(t.groupby('series').agg(n=('km','size'),density=('density','median'),straight=('straight','median'),
        height=('relief','count'),grade=('grade','count')))


if __name__=='__main__':
    build()
