"""Alternative archived event names and the ODbL OpenTrackData archive."""
import csv
from concurrent.futures import ThreadPoolExecutor
from field_fetch import ROOT,CACHE,WRC,SLUGS,get

ALIASES={'corsica':'france','sardinia':'italy','safari':'kenya','ypres':'belgium','acropolis':'greece',
         'arctic':'arcticfinland','canarias':'spain','newzealand':'new_zealand','cer':'centraleurope'}

def additional():
    yield 'opentrack.zip','https://github.com/chendo/opentrackdata/releases/download/v0.1.0/opentrackdata-geojson.zip'
    for y,events in SLUGS.items():
        for i,key in enumerate(events.split(),1):
            if key in ALIASES and not (CACHE/f'{y}-{i}.xml').exists():
                yield f'{y}-{i}-alt.xml', WRC+ALIASES[key]+f'_{y}.xml'
    for y in (2021,2022):
        yield f'{y}_Rally_Catalunya.html',f'https://en.wikipedia.org/wiki/{y}_Rally_Catalunya'

if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=3) as pool, (ROOT/'extra_download.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['file','source','sha256_or_error'])
        for row in pool.map(get,additional()):
            writer.writerow(row)
            f.flush()
            if len(row[-1])!=64:
                print(row[0],row[2])
