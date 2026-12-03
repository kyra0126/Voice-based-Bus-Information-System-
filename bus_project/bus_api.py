"""
4단계: 버스위치정보 API로 '기다리는 노선'에 현재 운행 중인 차량번호 목록을 가져옴.

- SeoulBusAPI : 서울특별시_버스위치정보조회 서비스 (ws.bus.go.kr)  → plainNo
- TagoBusAPI  : 국토교통부_(TAGO)_버스위치정보 (전국 지자체)       → vehicleno
- MockBusAPI  : 인증키 없이 테스트/시뮬레이션용 (json 파일 또는 dict)

인증키: 공공데이터포털(data.go.kr)에서 활용신청 후 '디코딩(Decoding)' 키 사용.
"""
import json
import time
import xml.etree.ElementTree as ET

import requests

import config


class BaseBusAPI:
    def __init__(self, cache_sec=config.API_CACHE_SEC):
        self.cache_sec = cache_sec
        self._cache = {}        # route_no -> (time, [plates])

    def get_vehicles(self, route_no):
        """노선 번호 → 현재 운행 중인 차량번호 리스트 (캐시 적용). 실패 시 None."""
        now = time.time()
        c = self._cache.get(route_no)
        if c and now - c[0] < self.cache_sec:
            return c[1]
        try:
            plates = [p.replace(" ", "") for p in self._fetch(route_no) if p]
        except Exception as e:
            print(f"[API] 조회 실패 ({type(e).__name__}: {e})")
            return c[1] if c else None
        self._cache[route_no] = (now, plates)
        return plates

    def _fetch(self, route_no):
        raise NotImplementedError


class MockBusAPI(BaseBusAPI):
    def __init__(self, routes=None, json_path=None):
        super().__init__(cache_sec=0)
        if json_path:
            with open(json_path, encoding="utf-8") as f:
                routes = json.load(f)
        self.routes = routes or {}

    def _fetch(self, route_no):
        return self.routes.get(str(route_no), [])


class SeoulBusAPI(BaseBusAPI):
    ROUTE_URL = "http://ws.bus.go.kr/api/rest/busRouteInfo/getBusRouteList"
    POS_URL = "http://ws.bus.go.kr/api/rest/buspos/getBusPosByRtid"

    def __init__(self, service_key=config.BUS_API_KEY, **kw):
        super().__init__(**kw)
        if not service_key:
            raise ValueError("BUS_API_KEY 환경변수 또는 --key 로 인증키를 넣어주세요.")
        self.key = service_key
        self._route_ids = {}

    def _get_xml(self, url, **params):
        r = requests.get(url, params={"serviceKey": self.key, **params}, timeout=5)
        r.raise_for_status()
        root = ET.fromstring(r.content)
        code = root.findtext(".//headerCd")
        if code not in (None, "0", "4"):           # 4 = 결과 없음
            raise RuntimeError(root.findtext(".//headerMsg"))
        return root

    def route_id(self, route_no):
        if route_no not in self._route_ids:
            root = self._get_xml(self.ROUTE_URL, strSrch=route_no)
            for it in root.iter("itemList"):
                if it.findtext("busRouteNm") == str(route_no):
                    self._route_ids[route_no] = it.findtext("busRouteId")
                    break
            else:
                raise RuntimeError(f"노선 '{route_no}'을(를) 찾을 수 없음")
        return self._route_ids[route_no]

    def _fetch(self, route_no):
        root = self._get_xml(self.POS_URL, busRouteId=self.route_id(route_no))
        return [it.findtext("plainNo") for it in root.iter("itemList")]


class TagoBusAPI(BaseBusAPI):
    ROUTE_URL = "https://apis.data.go.kr/1613000/BusRouteInfoInqireService/getRouteNoList"
    POS_URL = "https://apis.data.go.kr/1613000/BusLcInfoInqireService/getRouteAcctoBusLcList"

    def __init__(self, city_code, service_key=config.BUS_API_KEY, **kw):
        super().__init__(**kw)
        if not service_key:
            raise ValueError("BUS_API_KEY 환경변수 또는 --key 로 인증키를 넣어주세요.")
        self.key, self.city = service_key, str(city_code)
        self._route_ids = {}

    def _items(self, url, **params):
        p = {"serviceKey": self.key, "cityCode": self.city, "_type": "json",
             "numOfRows": 200, "pageNo": 1, **params}
        r = requests.get(url, params=p, timeout=5)
        r.raise_for_status()
        body = r.json()["response"]["body"]
        items = (body.get("items") or {})
        items = items.get("item", []) if isinstance(items, dict) else []
        return items if isinstance(items, list) else [items]

    def route_ids(self, route_no):
        if route_no not in self._route_ids:
            items = self._items(self.ROUTE_URL, routeNo=route_no)
            ids = [it["routeid"] for it in items if str(it.get("routeno")) == str(route_no)]
            if not ids:
                raise RuntimeError(f"노선 '{route_no}'을(를) 찾을 수 없음")
            self._route_ids[route_no] = ids     # 같은 번호가 상/하행 등으로 여러 개일 수 있음
        return self._route_ids[route_no]

    def _fetch(self, route_no):
        plates = []
        for rid in self.route_ids(route_no):
            plates += [it.get("vehicleno") for it in self._items(self.POS_URL, routeId=rid)]
        return plates


def make_api(kind, key=None, city_code=None, mock_file=None, mock_routes=None):
    if kind == "seoul":
        return SeoulBusAPI(key or config.BUS_API_KEY)
    if kind == "tago":
        return TagoBusAPI(city_code, key or config.BUS_API_KEY)
    return MockBusAPI(routes=mock_routes, json_path=mock_file)
