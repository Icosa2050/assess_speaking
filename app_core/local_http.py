"""Direct HTTP transport for requests confined to a loopback service."""
from urllib import request


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_local_request(req: request.Request, *, timeout: float):
    return request.build_opener(request.ProxyHandler({}), NoRedirect).open(req, timeout=timeout)
