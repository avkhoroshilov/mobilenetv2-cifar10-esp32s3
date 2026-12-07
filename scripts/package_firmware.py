"""Сохраняет переносимые образы ESP-IDF и проверяет адреса в Flash 4 МиБ."""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',default='firmware/build')
    p.add_argument('--output',default='firmware/prebuilt')
    p.add_argument('--model',default='firmware/main/model.espdl')
    p.add_argument('--results',default='results/hw2_linux_control')
    p.add_argument('--strip-tool')
    a=p.parse_args(); build=Path(a.build); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    flash=json.loads((build/'flasher_args.json').read_text()); images=[]
    for offset,relative in flash['flash_files'].items():
        source=build/relative; dest=out/relative
        dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(source,dest)
        size=dest.stat().st_size; end=int(offset,16)+size
        if end>4*2**20: raise ValueError(f'Образ {relative} превышает Flash 4 МиБ.')
        images.append({'offset':offset,'path':str(dest),'bytes':size,'end_address':end,'sha256':sha(dest)})
    shutil.copy2(build/'flasher_args.json',out/'flasher_args.json')
    source_elf=build/'hw2_cifar10.elf'; dest_elf=out/source_elf.name
    if a.strip_tool:
        subprocess.run([a.strip_tool,'--strip-debug','-o',str(dest_elf),str(source_elf)],check=True)
    else: shutil.copy2(source_elf,dest_elf)
    sdkconfig=build.parent/'sdkconfig'
    shutil.copy2(sdkconfig,out/'sdkconfig.build')
    app=next(i for i in images if int(i['offset'],16)==0x10000)
    info={'build_status':'passed','target':'esp32s3','esp_idf':'5.5.2','esp_dl':'3.3.15',
          'flash_bytes':4194304,'app_partition_bytes':0x3f0000,'app_bytes':app['bytes'],
          'app_partition_free_bytes':0x3f0000-app['bytes'],
          'highest_used_flash_address_exclusive':max(i['end_address'] for i in images),
          'model_bytes':Path(a.model).stat().st_size,'model_sha256':sha(a.model),
          'sdkconfig_sha256':sha(sdkconfig),'images':images,
          'full_firmware_fits_flash':app['bytes']<=0x3f0000,
          'wokwi_inference':'not_measured','device_ram_usage':'not_measured',
          'physical_board_latency':'not_measured'}
    result=Path(a.results)/'firmware_build.json';result.parent.mkdir(parents=True,exist_ok=True)
    result.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(info,ensure_ascii=False,indent=2))


if __name__=='__main__': main()
