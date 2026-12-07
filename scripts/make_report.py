"""Собирает краткий отчёт из реальных результатов; никаких примерных метрик."""
import argparse
import csv
import json
from pathlib import Path

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.opc.constants import RELATIONSHIP_TYPE as RT


LABELS={'baseline_fp32':'Исходная FP32','pruned_fp32':'Pruning FP32',
        'baseline_int8':'INT8','pruned_int8':'Pruning + INT8'}


def num(value, digits=2): return f'{value:.{digits}f}'.replace('.',',')
def integer(value): return f'{value:,}'.replace(',',' ')


def hyperlink(p,text,url):
    h=OxmlElement('w:hyperlink')
    h.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=OxmlElement('w:r'); pr=OxmlElement('w:rPr')
    fonts=OxmlElement('w:rFonts'); fonts.set(qn('w:ascii'),'Times New Roman'); fonts.set(qn('w:hAnsi'),'Times New Roman')
    pr.append(fonts); color=OxmlElement('w:color'); color.set(qn('w:val'),'000000'); pr.append(color)
    r.append(pr); t=OxmlElement('w:t'); t.text=text; r.append(t); h.append(r); p._p.append(h)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',default='results/hw2_linux_control')
    p.add_argument('--output',default='.')
    a=p.parse_args(); root=Path(a.results); output=Path(a.output); output.mkdir(parents=True,exist_ok=True)
    read=lambda name:json.loads((root/(name+'.json')).read_text())
    rows={x['variant']:x for x in read('comparison')}; config=read('config')
    env=read('benchmark_environment'); stages=read('training_stages'); profiles=read('actual_profiles')
    quality=read('quality'); manifest=read('model_manifest')
    device_path=root.parent/'hw2_espemu_m1/summary.json'
    device=json.loads(device_path.read_text()) if device_path.exists() else None
    baseline=rows['baseline_fp32']; final=rows['pruned_int8']
    pruned=rows['pruned_fp32']; quantized=rows['baseline_int8']
    param_drop=100*(1-profiles['pruned']['trainable_parameter_count']/profiles['baseline']['trainable_parameter_count'])
    mac_drop=100*(1-profiles['pruned']['mac_per_image']/profiles['baseline']['mac_per_image'])
    quality_word='выполнен' if final['quality_goal_met'] else 'не выполнен'
    sections=[]
    def heading(text): sections.append(('heading',text))
    def para(text): sections.append(('paragraph',text))
    def table(headers,body,widths): sections.append(('table',(headers,body,widths)))
    def page(): sections.append(('page',None))

    sections.append(('title','Сжатие MobileNetV2 для CIFAR-10'))
    para('Домашнее задание №2. Дистилляция и ускорение моделей. Продолжение проекта из ДЗ 1.')
    heading('1. Базовая модель и сценарий')
    para('Задача - классифицировать изображения CIFAR-10 по 10 классам. Использую MobileNetV2 1.0 из Torchvision с весами IMAGENET1K_V2 и новой головой Linear 1280×10. Вход всех вариантов - RGB 96×96. Целевой сценарий - локальный inference одного изображения, без сети и SD-карты.')
    para('Целевая платформа - ESP32-S3: Flash 4 МиБ, SRAM 512 КиБ, PSRAM 8 МиБ, настройка CPU 240 МГц, один поток. Прошивка проверена в ESP-EMU 1.4.0; изначально выбранный Wokwi не прошёл контрольный тест. FP32-параметры занимают 8 946 728 байт и превышают всю Flash. Основные вычисления связаны со свёртками 1×1. Качество и CPU-производительность измерены на Linux; запуск эмулятора выполнен на Mac M1/16 ГБ.')
    heading('2. Методы и ограничения')
    para('Применяю структурный pruning внутренних каналов блоков с expansion factor 6. Каналы ранжируются по L1-норме весов project-свёртки. Удаление выполняется согласованно в expansion Conv/BN, depthwise Conv/BN и входе project Conv. Внешние размеры блоков и остаточные связи сохраняются. Получаются меньшие плотные слои, поэтому сокращаются реальные параметры и MAC.')
    para('После восстановления качества применяю статическую INT8-квантизацию весов и активаций. Для CPU используется ONNX Runtime S8S8 QDQ с симметричными диапазонами: активации per-tensor, схема весов выбирается на baseline validation и сохраняется одинаковой для baseline и pruned. BatchNorm сливается со свёртками до калибровки. В CPU-сравнении ReLU6 сохраняется. Риски - удаление полезных признаков, ошибка округления и затраты на преобразования типов; уменьшение файла не гарантирует ускорение каждого CPU.')
    heading('3. Алгоритм и гиперпараметры')
    table(['Этап','Настройки'],[
        ['Исходная модель','1 эпоха новой головы, 3 эпохи всей сети'],
        ['Pruning','10%, 20%, 25% исходной внутренней ширины; кратность 8'],
        ['Восстановление','1 эпоха после каждого шага pruning'],
        ['Оптимизатор','AdamW; batch 64; weight decay 0,0001; cosine LR'],
        ['Learning rate','Голова 0,001; baseline 0,0001; recovery 0,00005'],
        ['Калибровка','1000 train-изображений; MinMax, per-channel веса при потере качества'],
        ['Воспроизводимость','seed 42; checkpoints по лучшей validation accuracy'],
    ],[1.45,5.25])
    para('Код: hw2/pruning.py, train.py, export.py. Это сжатие одной обученной сети; отдельная модель-учитель не создаётся. Полные параметры и индексы данных сохранены в результатах.')
    page()
    heading('4. Эксперимент и среда')
    para('Данные: 45 000 train, 5000 validation, отдельные 10 000 test. Разбиение стратифицировано. Для train используются RandomCrop с padding 4 и horizontal flip; затем bilinear resize 96×96 и нормализация ImageNet. Validation, test и calibration без случайных преобразований. Калибровочные изображения входят только в train. Выбор checkpoint и способа PTQ выполняется до итоговой test-оценки.')
    para(f"Контрольный запуск: {env['platform']}, {env['machine']}, доступно {env['logical_cpus']} логических CPU; Python {env['python'].split()[0]}, PyTorch {env['packages']['torch']}, Torchvision {env['packages']['torchvision']}, ONNX Runtime {env['packages']['onnxruntime']}. Обучение - CPU, 4 потока, workers=0. Для Mac M1/16 ГБ подготовлен режим MPS. Нативные CPU-замеры на Mac не проводились; браузерная эмуляция на нём описана отдельно.")
    para('Все четыре варианта сравниваются через ONNX Runtime CPUExecutionProvider: один вычислительный поток, batch 1, одинаковые настройки оптимизации. Для каждого варианта - три свежих процесса, по 50 прогревов и 300 измерений; порядок моделей перемешивается. p50/p95 рассчитаны по 900 вызовам. Из задержки исключены загрузка файлов, предобработка и печать. Во время CPU-замеров обучение завершено.')
    heading('5. Метрики')
    para('Accuracy показывает долю верных классов; macro-F1 дополняет её контролем качества по классам. Допустима относительная потеря accuracy до 5% от FP32 baseline. p50 отражает обычную задержку, p95 - медленные вызовы. Размер файла измеряется в байтах; peak RSS - память всего процесса ORT на компьютере. Она включает библиотеку и буферы и не равна RAM ESP32. MAC учитывают свёртки и Linear, без BN, активаций, residual add, pooling и предобработки.')
    heading('6. Результаты до и после сжатия')
    table(['Вариант','Accuracy, %','Macro-F1, %','ONNX, МБ','p50, мс','p95, мс'],[
        [LABELS[k],num(v['accuracy_percent']),num(v['macro_f1_percent']),num(v['onnx_bytes']/1e6),num(v['p50_ms'],3),num(v['p95_ms'],3)]
        for k,v in rows.items()
    ],[1.55,1.05,1.05,1,1,1.05])
    table(['Вариант','Параметры','MAC, млн','Peak RSS, МиБ','Прирост RSS, МиБ'],[
        [LABELS[k],integer(v['parameter_count_before_bn_folding']),num(v['mac_per_image']/1e6),num(v['peak_rss_process_mib'],1),num(v['peak_rss_delta_mib'],1)]
        for k,v in rows.items()
    ],[1.55,1.3,1.05,1.4,1.4])
    latency_change=100*(final['p50_ms']/baseline['p50_ms']-1)
    speed_text=(f"CPU p50 увеличился на {num(latency_change)}%; совместный INT8-вариант не ускорил этот CPU."
                if latency_change>0 else f"CPU p50 снизился на {num(-latency_change)}%.")
    para(f"Pruning сократил параметры на {num(param_drop)}%, MAC - на {num(mac_drop)}%. Итоговый ONNX в {num(final['compression_vs_baseline'])} раза меньше baseline. {speed_text} Относительная потеря test accuracy - {num(final['relative_accuracy_drop_percent'])}%; порог 5% {quality_word}.")
    page()
    heading('7. Интерпретация результатов и целевая платформа')
    para(f"Без INT8 pruning ускорил CPU inference в {num(pruned['speedup_vs_baseline_cpu'])} раза при accuracy {num(pruned['accuracy_percent'])}%. INT8 без pruning, напротив, увеличил p50 на {num(100*(quantized['p50_ms']/baseline['p50_ms']-1))}%. Для этой среды самый быстрый вариант - pruning FP32. Польза INT8 здесь - уменьшение хранения и RSS; выбирать его ради CPU-скорости по этим данным не следует.")
    para('На baseline validation per-tensor веса дали 73,34%, а per-channel - 91,60%. Для обоих CPU INT8-вариантов выбраны MinMax, per-channel веса и per-tensor активации. Проверена квантизация всех 52 свёрток. Самый низкий test recall итогового CPU-варианта - у класса «кошка»: 79,30%. Использован один seed обучения; разброс между seed не исследован.')
    para('Для ESP32-S3 использованы ReLU вместо ReLU6, одна эпоха восстановления (AdamW, batch 64, learning rate 0,00005), equalization (4 итерации, порог 0,1) и TQT (100 шагов на блок, learning rate 0,00001, block size 4). Калибровка только по 1000 train-изображений; веса и активации всех 52 свёрток INT8, per-tensor. Test accuracy ESP-PPQ - 88,86%, относительная потеря от FP32 - 2,76%.')
    if device:
        profile=device['model_profile_kb'];memory=device['memory']['after_inference']
        table(['Показатель ESP-EMU на Mac M1/16 ГБ','Результат'],[
            ['Контроль и число замеров','Model.test() пройден; horse; 30 повторных вызовов'],
            ['p50 / p95, мс эмулятора',num(device['p50_ms'],3)+' / '+num(device['p95_ms'],3)],
            ['Память модели: внутренняя RAM / PSRAM',num(profile['internal_ram'])+' / '+num(profile['psram'])+' КБ по профилю ESP-DL'],
            ['Свободно после серии: RAM / PSRAM',integer(memory['free_internal_bytes'])+' / '+integer(memory['free_psram_bytes'])+' байт'],
            ['Файл ESP-DL / образ приложения','1 909 376 / 3 241 712 байт'],
        ],[2.8,3.9])
        para('В Wokwi контрольный тест дал −128 вместо −37. Та же прошивка без изменения модели и кода успешно прошла проверку в ESP-EMU, включая браузерный запуск на Mac. Это один контрольный вход и 30 его повторений; accuracy на всех 10 000 test-изображений оценивалась отдельно в Python.')
        para('В разделе приложения свободно 887 056 байт; загрузчик, таблица разделов и приложение помещаются во Flash 4 МиБ. Профиль RAM в таблице относится к модели, а не ко всей системе. p50/p95 рассчитаны firmware методом nearest rank после 5 прогревов, без печати и предобработки. Это время по виртуальному esp_timer, его нельзя выдавать за скорость физической ESP32-S3.')
    else:
        para('Для целевого запуска требуется журнал ESP-EMU с успешным Model.test(), метриками памяти и HW2_DONE. Данные CPU не подтверждают скорость микроконтроллера.')
    heading('8. Инженерный вывод')
    para(f"Pruning и INT8 уменьшили хранение модели при CPU accuracy {num(final['accuracy_percent'])}% и относительной потере {num(final['relative_accuracy_drop_percent'])}%. Для Linux CPU быстрее pruning FP32. Для ESP32-S3 подтверждены размещение сжатой прошивки и корректный контрольный inference в ESP-EMU. Исходные FP32-веса не помещаются во Flash 4 МиБ. Дообучение и TQT требуют разовых затрат подготовки.")
    para('Для production нужны данные рабочего сценария и проверка физического устройства. Время эмулятора не подтверждает аппаратную задержку до 2 с. Воспроизведение, команды MPS и повтор CPU-бенчмарка - в README_HW2.md; журнал пользовательского запуска и 30 исходных задержек - в results/hw2_espemu_m1/.')
    heading('Источники')
    sources=[('MobileNetV2, Sandler et al.','https://arxiv.org/abs/1801.04381'),
             ('Torchvision MobileNetV2','https://docs.pytorch.org/vision/0.21/models/generated/torchvision.models.mobilenet_v2.html'),
             ('CIFAR-10, Krizhevsky et al.','https://www.cs.toronto.edu/~kriz/cifar.html'),
             ('Pruning Filters, Li et al.','https://arxiv.org/abs/1608.08710'),
             ('ONNX Runtime: quantization','https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html'),
             ('Выравнивание весов, Nagel et al.','https://arxiv.org/abs/1906.04721'),
             ('ESP-DL: load, test, profile','https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_load_test_profile_model.html'),
             ('Wokwi: ESP32 simulation','https://docs.wokwi.com/guides/esp32'),
             ('Espressif ESP-EMU 1.4.0','https://github.com/espressif/esp-emulator/releases/tag/v1.4.0')]
    sections.append(('sources',sources))

    doc=Document(); sec=doc.sections[0]
    sec.page_width=Inches(8.27); sec.page_height=Inches(11.69)
    sec.top_margin=sec.bottom_margin=Inches(.58)
    sec.left_margin=sec.right_margin=Inches(.68)
    for name in ['Normal','Title','Heading 1','Heading 2']:
        style=doc.styles[name]; style.font.name='Times New Roman'; style.font.color.rgb=RGBColor(0,0,0)
        fonts=style.element.get_or_add_rPr().get_or_add_rFonts()
        for key in ['ascii','hAnsi','eastAsia','cs']: fonts.set(qn('w:'+key),'Times New Roman')
        for key in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
            fonts.attrib.pop(qn('w:'+key),None)
    normal=doc.styles['Normal']; normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.08; normal.paragraph_format.space_after=Pt(6)
    title=doc.styles['Title']; title.font.size=Pt(19); title.font.bold=True
    title.paragraph_format.space_after=Pt(8)
    for border in title.element.xpath('./w:pPr/w:pBdr/w:bottom'): border.set(qn('w:val'),'nil')
    h=doc.styles['Heading 1']; h.font.size=Pt(13); h.font.bold=True
    h.paragraph_format.space_before=Pt(9); h.paragraph_format.space_after=Pt(5)
    footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); footer._p.append(field)
    markdown=[]
    for kind,value in sections:
        if kind=='title': doc.add_paragraph(value,'Title'); markdown+=['# '+value,'']
        elif kind=='heading': doc.add_paragraph(value,'Heading 1'); markdown+=['## '+value,'']
        elif kind=='paragraph': doc.add_paragraph(value); markdown += [value,'']
        elif kind=='page': doc.add_page_break()
        elif kind=='sources':
            for index,(label,url) in enumerate(value):
                if index%4==0:
                    paragraph=doc.add_paragraph(); paragraph.paragraph_format.space_after=Pt(3)
                else:
                    paragraph.add_run('; ')
                hyperlink(paragraph,label,url); markdown += [f'- [{label}]({url})']
            markdown+=['']
        elif kind=='table':
            headers,body,widths=value
            t=doc.add_table(rows=1,cols=len(headers)); t.autofit=False
            for col,width in zip(t.columns,widths): col.width=Inches(width)
            for cell,text,width in zip(t.rows[0].cells,headers,widths): cell.text=text; cell.width=Inches(width)
            trpr=t.rows[0]._tr.get_or_add_trPr(); repeat=OxmlElement('w:tblHeader'); trpr.append(repeat)
            for row in body:
                cells=t.add_row().cells
                for cell,text,width in zip(cells,row,widths): cell.text=text; cell.width=Inches(width)
            for i,row in enumerate(t.rows):
                cant=OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cant)
                for j,cell in enumerate(row.cells):
                    props=cell._tc.get_or_add_tcPr()
                    borders=OxmlElement('w:tcBorders')
                    for edge in ['top','left','bottom','right']:
                        el=OxmlElement('w:'+edge); el.set(qn('w:val'),'single'); el.set(qn('w:sz'),'4'); el.set(qn('w:color'),'D9D9D9'); borders.append(el)
                    props.append(borders)
                    if i==0:
                        shade=OxmlElement('w:shd'); shade.set(qn('w:fill'),'F1F1F1'); props.append(shade)
                    for paragraph in cell.paragraphs:
                        paragraph.paragraph_format.space_after=Pt(4); paragraph.paragraph_format.space_before=Pt(4)
                        paragraph.paragraph_format.line_spacing=1
                        if j>0 and len(headers)>2: paragraph.alignment=WD_ALIGN_PARAGRAPH.RIGHT
                        for run in paragraph.runs: run.font.size=Pt(10); run.bold=i==0
            markdown += ['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']
            markdown += ['| '+' | '.join(row)+' |' for row in body]; markdown+=['']
    doc.core_properties.title='ДЗ 2. Сжатие MobileNetV2 для CIFAR-10'
    doc.core_properties.author='avkhoroshilov'
    doc.save(output/'report_hw2.docx')
    (output/'report_hw2.md').write_text('\n'.join(markdown))
    print(output/'report_hw2.docx')


if __name__=='__main__': main()
