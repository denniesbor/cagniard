"""
Role: Prepare native MT measurements from XML products.
Description: Checks the full station inventory, geographic orientation, and usable periods.
Author: Dennies Bor
"""
from pathlib import Path
import hashlib
import json
import os
import warnings
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from models import ROOT
from mt_tl.emtf import load_site,usable_band,DEFAULT_EMTF_ROOT

HERE=Path(__file__).resolve().parent


def prepare():
    base=Path(os.environ.get('CONDUCTIVITY_EMTF_ROOT',DEFAULT_EMTF_ROOT.parent))
    directory=HERE/'data'
    directory.mkdir(exist_ok=True)
    catalog=base/'USMTArray_unique_grid_points_1616_sites.txt'
    catalog_sites=pd.read_csv(catalog).Site
    if catalog_sites.isna().any() or catalog_sites.duplicated().any():
        raise ValueError('The USGS MT station inventory must contain unique identifiers')
    accepted=set(catalog_sites)
    seen=set()
    native,sites,sources,inventory={ },[],[],[]
    for path in sorted(base.rglob('*.xml')):
        xml=ET.parse(path).getroot()
        name=xml.findtext('./Site/Id')
        record=dict(site=name,path=str(path.relative_to(base)),in_station_inventory=name in accepted,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        if name not in accepted:
            inventory.append(dict(**record,status='outside_station_inventory'))
            continue
        if name in seen:
            raise ValueError(f'Multiple XML products for network station: {name}')
        seen.add(name)
        orientation=xml.find('./Site/Orientation')
        if orientation is None or orientation.attrib.get('angle_to_geographic_north') is None or abs(float(orientation.attrib['angle_to_geographic_north']))>1e-8 or (orientation.text or '').strip()!='orthogonal':
            raise ValueError(f'Geographic orientation needs resolution: {name}')
        with warnings.catch_warnings(record=True) as messages:
            site=load_site(path)
        if site is None:
            raise ValueError(f'Unreadable network tensor: {name}')
        good=usable_band(site)
        if good.sum()<8:
            raise ValueError(f'Fewer than eight usable native bands: {name}')
        for suffix,array in [('periods',site.periods[good]),('impedance',site.impedance[:,good]),('variance',site.variance[:,good])]:
            native[name+'__'+suffix]=array
        sites.append(dict(site=name,latitude=site.latitude,longitude=site.longitude,rating=site.rating))
        record.update(rating=site.rating,usable_periods=int(good.sum()),angle_to_geographic_north=0.,
                      reader_warnings=[str(w.message) for w in messages])
        sources.append(record)
        inventory.append(dict(**record,status='included'))
    if set(s['site'] for s in sites)!=accepted:
        raise ValueError('Not every USGS MT station has a unique accepted input')
    existing=directory/'native_observations.npz'
    if existing.exists():
        with np.load(existing) as before:
            if set(before.files)!=set(native) or any(not np.array_equal(before[key],value) for key,value in native.items()):
                raise ValueError('Measurement inputs changed. Use a new result directory before refitting.')
    np.savez_compressed(existing,**native)
    pd.DataFrame(sites).to_csv(directory/'network_sites.csv',index=False)
    pd.DataFrame(inventory).to_csv(directory/'product_inventory.csv',index=False)
    (directory/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    # Paths are relative to the archive root so the record does not depend on the machine.
    summary=dict(total_local_products=len(inventory),network_products=len(sites),source_root='CONDUCTIVITY_EMTF_ROOT',
        station_catalog=catalog.name,station_catalog_sha256=hashlib.sha256(catalog.read_bytes()).hexdigest(),
        band_selection='10 to 10000 s, finite tensor, positive finite variances, scalar relative error <= 0.25',
        site_selection='Full USGS MT station inventory used in this study with at least eight usable native bands',
        tensor_order=['xx','xy','yx','yy'],impedance_unit='ohm',variance_unit='ohm squared')
    (directory/'selection.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Prepared {len(sites)} network products from {len(inventory)} XML products',flush=True)


if __name__=='__main__':
    prepare()
