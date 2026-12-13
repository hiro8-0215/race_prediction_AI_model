"""Cache public, non-executable course and rally classification archives."""
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import unquote,quote
import re
from html.parser import HTMLParser
from zipfile import ZipFile

ROOT = Path('output/field')
CACHE = ROOT/'raw'
SHARED = Path('../../shared/.data-cache')
URL = 'https://codeload.github.com/GameDev-Toolkit/global-motorsport-circuits-json/zip/refs/heads/main'
WRC = 'https://webapps2.wrc.com/2020/web/live/kml/'
SLUGS = {
2019:'montecarlo sweden mexico corsica argentina chile portugal sardinia finland germany turkey wales spain',
2020:'montecarlo sweden mexico estonia turkey sardinia monza',
2021:'montecarlo arctic croatia portugal sardinia safari estonia ypres acropolis finland spain monza',
2022:'montecarlo sweden croatia portugal sardinia safari estonia finland ypres acropolis newzealand spain japan',
2023:'montecarlo sweden mexico croatia portugal sardinia safari estonia finland acropolis chile cer japan',
2024:'montecarlo sweden safari croatia portugal sardinia poland latvia finland acropolis chile cer japan',
2025:'montecarlo sweden safari canarias portugal sardinia acropolis estonia finland paraguay chile cer japan saudiarabia',
2026:'montecarlo sweden safari croatia canarias portugal japan acropolis estonia finland paraguay chile sardinia'
}
class Links(HTMLParser):
    def __init__(self,y):
        super().__init__()
        self.year = y
        self.links = []
    def handle_starttag(self,tag,attrs):
        url = dict(attrs).get('href','')
        if tag=='a' and re.match(r'(?:\./|/wiki/)'+str(self.year)+'_',url) and '#' not in url:
            link = unquote(url.split('/')[-1])
            if ('Rally' in link or 'Corse' in link) and 'Championship' not in link and link not in self.links:
                self.links.append(link)


def jobs():
    yield 'maps.zip',URL
    yield 'talladega.geojson','https://github.com/chendo/opentrackdata/releases/download/v0.1.0/talladega.geojson'
    for y,s in SLUGS.items():
        links = Links(y)
        links.feed((SHARED/f'wrc-entries-{y}.html').read_text(encoding='utf8'))
        for link in links.links:
            yield link+'.html','https://en.wikipedia.org/wiki/'+quote(link)
        for n,slug in enumerate(s.split(),1):
            yield f'{y}-{n}.xml',WRC+f'{slug}_{y}.xml'


def get(job):
    name,url = job
    path = CACHE/name
    try:
        if not path.exists():
            req = Request(url,headers={'User-Agent':'MotorsportResearch/1.0 (historical race data analysis)'})
            with urlopen(req,timeout=15) as response:
                buf = response.read(16000000)
            if len(buf)>=16000000 or (name.endswith('.xml') and b'<kml' not in buf[:1500]):
                raise ValueError('unexpected content')
            path.write_bytes(buf)
        return [name,url,hashlib.sha256(path.read_bytes()).hexdigest()]
    except Exception as e:
        return [name,url,str(e)[:120]]


if __name__=='__main__':
    CACHE.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        with (ROOT/'download.csv').open('w',newline='',encoding='utf8') as f:
            writer = csv.writer(f)
            writer.writerow(['file','source','sha256_or_error'])
            for row in pool.map(get,jobs()):
                writer.writerow(row)
                f.flush()
                if len(row[-1])!=64:
                    print(row[0],row[2],flush=True)
