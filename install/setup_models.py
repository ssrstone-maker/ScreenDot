"""Install verified model files relative to this checkout. No API credentials."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[1]
HF='https://huggingface.co/'
RAPID='https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.4.0/onnx/'
MT=HF+'JustFrederik/nllb-200-distilled-600M-ct2-int8/resolve/302d78f00e6fdb50a1064059df7c392b735e9d05/'
OCR=HF+'onnx-community/manga-ocr-base-ONNX/resolve/f9023406bb2f6b17df67bc4a327c56ecd20611f0/onnx/'
QWEN=HF+'unsloth/Qwen3.5-9B-GGUF/resolve/3885219b6810b007914f3a7950a8d1b469d598a5/'
LLAMA='https://github.com/ggml-org/llama.cpp/releases/download/b13363/'
LIB='lib/rapidocr/models/'
LIGHT={
    LIB+'ch_PP-OCRv4_det_infer.onnx':(RAPID+'PP-OCRv4/det/ch_PP-OCRv4_det_infer.onnx','d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9'),
    LIB+'ch_PP-OCRv4_rec_infer.onnx':(RAPID+'PP-OCRv4/rec/ch_PP-OCRv4_rec_infer.onnx','48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b'),
    LIB+'en_PP-OCRv4_rec_infer.onnx':(RAPID+'PP-OCRv4/rec/en_PP-OCRv4_rec_infer.onnx','e8770c967605983d1570cdf5352041dfb68fa0c21664f49f47b155abd3e0e318'),
    LIB+'japan_PP-OCRv4_rec_infer.onnx':(RAPID+'PP-OCRv4/rec/japan_PP-OCRv4_rec_infer.onnx','e1075a67dba758ecfc7ebc78a10ae61c95ac8fb66a9c86fab5541e33f085cb7a'),
    'models/ocr/ppv5-det.onnx':(RAPID+'PP-OCRv5/det/ch_PP-OCRv5_mobile_det.onnx','4d97c44a20d30a81aad087d6a396b08f786c4635742afc391f6621f5c6ae78ae'),
    'models/ocr/ppv5-server.onnx':(RAPID+'PP-OCRv5/rec/ch_PP-OCRv5_rec_server_infer.onnx','e09385400eaaaef34ceff54aeb7c4f0f1fe014c27fa8b9905d4709b65746562a'),
    'models/ocr/encoder_model_quantized.onnx':(OCR+'encoder_model_uint8.onnx','a73e7a9959f3412f4d0ab60c8cd0f71c29e7e29a2e52a1e184ad6f2be3b892e3'),
    'models/ocr/decoder_model_quantized.onnx':(OCR+'decoder_model_quantized.onnx','2e7177d2b0a59f1c612b694ed70c13971bee765cc2b2bc7bc9376e4753652f27'),
    'models/ocr/vocab.txt':(HF+'kha-white/manga-ocr-base/resolve/aa6573bd10b0d446cbf622e29c3e084914df9741/vocab.txt','344fbb6b8bf18c57839e924e2c9365434697e0227fac00b88bb4899b78aa594d'),
    'models/detect/comic-text-detector.onnx':(HF+'mayocream/comic-text-detector-onnx/resolve/a5d67ec772adef819ef5b0e7aa701fcf4c8bf74a/comic-text-detector.onnx','1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f'),
    'models/mt/model.bin':(MT+'model.bin','ed1beaf75134de7505315a5223162f56acff397eff6b50638a500d3936fe707b'),
    'models/mt/config.json':(MT+'config.json','0c2f6fa2057c7264d052fb4a62ba3476eeae70487acddfa8e779a53a00cbf44c'),
    'models/mt/sentencepiece.bpe.model':(MT+'sentencepiece.bpe.model','14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a'),
    'models/mt/shared_vocabulary.txt':(MT+'shared_vocabulary.txt','a132a83330f45514c2476eb81d1d69b3c41762264d16ce0a7ea982e5d6c728e5'),
}
EXTRA={
    'models/restore/lama.onnx':(HF+'Carve/LaMa-ONNX/resolve/c3c0c9e468934d62e79c329e35d82dd09ff8c444/lama_fp32.onnx','1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6')
}
PRECISE={
    'models/context/Qwen3.5-9B-Q4_K_M.gguf':(QWEN+'Qwen3.5-9B-Q4_K_M.gguf','03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'),
    'models/context/mmproj-F16.gguf':(QWEN+'mmproj-F16.gguf','f70dc3509053962b0d0d3ee8a7eacebf5d60aa560cad78254ae8698516ae029f'),
    'install/downloads/server.zip':(LLAMA+'llama-b13363-bin-win-cuda-12.4-x64.zip','87e4ea5854f3998c5ce10cee83dc088cb72a170395615e7163895d64eb48c3e8'),
    'install/downloads/cuda.zip':(LLAMA+'cudart-llama-bin-win-cuda-12.4-x64.zip','8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6')
}
OTHER={'b526dccf064fcb0bcfdb425a64c0a3b1a4f45c4b9961eb1dc0f14e143b8c4b2d':'models/ocr/encoder_model_quantized.onnx',
       '31fabafa8ced08010d8c4851880afe1d8c062284606ea8ef3eb779637f022dd9':'models/ocr/decoder_model_quantized.onnx'}

NDL='https://raw.githubusercontent.com/ndl-lab/ndlocr-lite/339d8e458774f8f63b833135df16ccae500eb04a/'
HAND={
    'models/hand/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx':(NDL+'src/model/parseq-ndl-24x384-50-tiny-278epoch-261124.onnx','d3dd9e7733aeff5c9f50687c7da6e8d01915a0bf07cfbefe1d9ac58241c61471'),
    'models/hand/NDLmoji.yaml':(NDL+'src/config/NDLmoji.yaml','f6ad5a2de444b495155866af811cf1a98309dcae3225db802767ea531a2dc529'),
    'models/hand/LICENCE':(NDL+'LICENCE','12538e73c4a1e05fc0c0b75d9d4de657f139d94ebc5f44b03a84cc1f793358f0'),
    'models/hand/README.md':(NDL+'README.md','7d4e7867be79ef76899a6e33461daE040d341e91f3e1a9cc999b787d114f8b30'.lower())}

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def fetch(name,url,expected,check):
    dest=ROOT/name
    if dest.is_file():
        h=digest(dest)
        if h==expected or OTHER.get(h)==name:return
        raise ValueError('기존 파일이 배포본과 다릅니다. 덮어쓰지 않았습니다.')
    if check:raise ValueError('파일 없음')
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(dest.suffix+'.part')
    code=subprocess.call(['curl.exe','--proto','=https','--proto-redir','=https','-fLsS','--retry','2','--connect-timeout','20','--speed-limit','1000','--speed-time','90','-o',str(tmp),url])
    if code:raise ValueError(f'다운로드 실패 ({code})')
    if digest(tmp)!=expected:raise ValueError('SHA-256 불일치. 설치하지 않았습니다.')
    tmp.rename(dest)

def extract(path,check):
    folder=ROOT/'runtime/llama-b13363'
    if not check:folder.mkdir(parents=True,exist_ok=True)
    with ZipFile(path) as archive:
        for item in archive.infolist():
            file=Path(item.filename)
            if file.suffix.lower()!='.dll' and file.name!='llama-server.exe':continue
            dest=folder/file.name
            if dest.exists():
                with archive.open(item) as f:
                    if digest(dest)!=hashlib.file_digest(f,'sha256').hexdigest():raise ValueError(file.name+' 버전 불일치')
            elif check:raise ValueError(file.name+' 누락')
            else:
                tmp=dest.with_suffix(dest.suffix+'.part')
                with archive.open(item) as f,tmp.open('wb') as out:shutil.copyfileobj(f,out)
                tmp.rename(dest)

def main():
    cmd=argparse.ArgumentParser()
    cmd.add_argument('mode',choices=['light','precise','restore','hand'])
    cmd.add_argument('--check',action='store_true')
    cmd.add_argument('--list',action='store_true')
    args=cmd.parse_args()
    if args.mode in ('light','precise') and not args.list:
        print('NLLB-200 / CC BY-NC 4.0 / 비상업용 / https://huggingface.co/JustFrederik/nllb-200-distilled-600M-ct2-int8',flush=True)
    files={'light':LIGHT,'precise':LIGHT|PRECISE,'restore':EXTRA,'hand':HAND}[args.mode]
    failures=0
    for index,(name,(url,h)) in enumerate(files.items(),1):
        if args.list:
            print(name,url,h)
            continue
        print(f'[{index}/{len(files)}] {name}',flush=True)
        try:
            fetch(name,url,h,args.check)
            if name.endswith('.zip'):extract(ROOT/name,args.check)
        except (OSError,ValueError) as e:
            failures+=1
            print(e,url,flush=True)
    if failures:raise SystemExit(f'{failures}개 항목 확인 필요. 성공한 파일은 유지됩니다.')
    if not args.list:print('검사 완료',ROOT)
if __name__=='__main__':main()
