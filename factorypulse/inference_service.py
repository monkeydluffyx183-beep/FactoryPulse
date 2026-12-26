"""Inference service entrypoint."""

from .service_apps import make_service_app

app = make_service_app("inference")


def main() -> None:
    import uvicorn

    from .config import get_settings

    settings = get_settings()
    uvicorn.run(app, host=settings.api_host, port=8001)


if __name__ == "__main__":
    main()
