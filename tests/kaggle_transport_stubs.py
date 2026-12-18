import sys
from types import ModuleType


def install_sdk(monkeypatch):
    # The retriever imports this request type lazily. Keep these tests independent
    # of an installed Kaggle SDK and never construct a real API client.
    names = (
        "kagglesdk",
        "kagglesdk.kernels",
        "kagglesdk.kernels.types",
        "kagglesdk.kernels.types.kernels_api_service",
    )
    for name in names[:-1]:
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)
    service = ModuleType(names[-1])

    class ApiListKernelSessionOutputRequest:
        pass

    class ApiDownloadKernelOutputRequest:
        pass

    service.ApiListKernelSessionOutputRequest = ApiListKernelSessionOutputRequest
    service.ApiDownloadKernelOutputRequest = ApiDownloadKernelOutputRequest
    monkeypatch.setitem(sys.modules, names[-1], service)


class _ResponsePage:
    def __init__(self, files, next_page_token=None):
        self.files = files
        self.next_page_token = next_page_token


class _Redirect:
    def __init__(self, url):
        self.url = url


class _File:
    def __init__(self, file_name, url):
        self.file_name = file_name
        self.url = url


class _KernelsClient:
    def __init__(self, pages):
        self.pages = list(pages)
        self.requests = []
        self.exact_requests = []
        self.exact_files = {
            item.file_name: item
            for page in self.pages
            for item in page.files
        }
        self.kernels_api_client = self

    def list_kernel_session_output(self, request):
        self.requests.append(request)
        return self.pages[len(self.requests) - 1]

    def download_kernel_output(self, request):
        self.exact_requests.append(request)
        return _Redirect(self.exact_files[request.file_path].url)


class _Client:
    def __init__(self, pages):
        self.kernels = _KernelsClient(pages)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class _Api:
    CONFIG_NAME_USER = "username"

    def __init__(self, username, pages):
        self.username = username
        self.client = _Client(pages)
        self.client_builds = 0

    def get_config_value(self, key):
        assert key == self.CONFIG_NAME_USER
        return self.username

    def build_kaggle_client(self):
        self.client_builds += 1
        return self.client


class _HttpResponse:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def iter_content(self, chunk_size):
        assert chunk_size in (65536, 1024 * 1024)
        for offset in range(0, len(self.payload), 7):
            yield self.payload[offset : offset + 7]


class _Http:
    def __init__(self, payloads, *, fail_once=None):
        self.payloads = payloads
        self.fail_once = dict(fail_once or {})
        self.urls = []

    def get(self, url, *, stream, timeout):
        assert stream is True
        assert timeout == (30, 60)
        self.urls.append(url)
        if url in self.fail_once:
            raise self.fail_once.pop(url)
        payload = self.payloads[url]
        if isinstance(payload, Exception):
            raise payload
        return _HttpResponse(payload)
