"""Объединяет готовые образы ESP-IDF, сохраняя исходные байты и адреса Flash."""
import argparse
import hashlib
import json
from pathlib import Path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prebuilt',default='firmware/prebuilt')
    p.add_argument('--output',default='firmware/prebuilt/merged-binary.bin')
    a=p.parse_args();root=Path(a.prebuilt)
    config=json.loads((root/'flasher_args.json').read_text())
    image=bytearray(b'\xff'*(4*1024*1024))
    for offset,name in config['flash_files'].items():
        start=int(offset,16);data=(root/name).read_bytes()
        if start+len(data)>len(image):raise ValueError('Образ превышает Flash 4 МиБ.')
        image[start:start+len(data)]=data
    output=Path(a.output);output.parent.mkdir(parents=True,exist_ok=True);output.write_bytes(image)
    print(str(output),len(image),hashlib.sha256(image).hexdigest())
