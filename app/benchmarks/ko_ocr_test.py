"""Korean OCR on the Pepper&Carrot colour crops: Paddle 1x/2x, Paddle-manga 1x/2x, Hayai 512/1024 patches, 2x.
Usage: .venv/bin/python -I benchmarks/ko_ocr_test.py paddle|hayai  -> adds results to out/ko_ocr/results.json"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]  # app/, the app's folder: its out/ and ocr_engines.py
sys.path.insert(0, str(ROOT))
from PIL import Image
import ocr_engines

HERE = ROOT / "out" / "ko_ocr"  # results.json lives here
CROPS = ROOT / "out" / "crops"
GT = {  # hand transcription of the crops
 "pc_e31p02/01.png": "그라위타티오나스 스히엘두스!", "pc_e31p02/02.png": "그냥은 못 져!",
 "pc_e37p01/00.png": "오, 오늘 장날인가 봐.", "pc_e37p01/01.png": "휴...", "pc_e37p01/02.png": "여기 오게 되니까 기분이 좋네!",
 "pc_e37p01/03.png": "등산하기 전에 먹을 거를 챙겨서 올라가자.", "pc_e37p01/04.png": "네가 좋아할 줄 알았어!",
 "pc_e37p02/00.png": "현상수배",
 "pc_e37p03/00.png": "가자, 우리 정체가 들통나기 전에 여기를 빠져나가야겠어.",
 "pc_e37p03/01.png": "가자, 우리 정체가 들통나기 전에 여기를 빠져나가야겠어.",
 "pc_e37p03/02.png": "가자, 우리 정체가 들통나기 전에 여기를 빠져나가야겠어. 지금 우리한테는 더 중요한 문제가 있으니까...",
 "pc_e37p03/03.png": "이걸 진짜 방방곡곡 붙여놨구나.", "pc_e37p03/04.png": "지금 우리한테는 더 중요한 문제가 있으니까...",
 "pc_e37p03/05.png": "이런 외진 곳에까지.", "pc_e37p03/06.png": "저 불빛...", "pc_e37p03/07.png": "빙고!",
 "pc_e37p03/08.png": "둥지 근처에 있는 게", "pc_e37p03/09.png": "우리가 둥지 근처에 있는 게 확실해.",
}


def up(im, k):
    return im.resize((im.width * k, im.height * k), Image.LANCZOS) if k > 1 else im


def variants(which):
    if which == "paddle":
        p, m = ocr_engines.eng_llama(8081), ocr_engines.eng_llama(8082)
        return {"paddle_1x": lambda im: p(im), "paddle_2x": lambda im: p(up(im, 2)),
                "pmanga_1x": lambda im: m(im), "pmanga_2x": lambda im: m(up(im, 2))}
    h5, h10 = ocr_engines.eng_hayai(512), ocr_engines.eng_hayai(1024)
    return {"hayai_512": lambda im: h5(im), "hayai_1024": lambda im: h10(im), "hayai_2x": lambda im: h5(up(im, 2))}


def main():
    out_f = HERE / "results.json"
    res = json.loads(out_f.read_text()) if out_f.exists() else {}
    for name, f in variants(sys.argv[1]).items():
        res[name] = {}
        for k in GT:
            try:
                res[name][k] = f(Image.open(CROPS / k).convert("RGB"))
            except Exception as e:
                res[name][k] = f"ERROR {e}"
        print(name, "done", flush=True)
        out_f.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
