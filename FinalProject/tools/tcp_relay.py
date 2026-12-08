#!/usr/bin/env python3
"""Forward TCP connections: listen on LISTEN_HOST:LISTEN_PORT, connect to TARGET.

Used only when the UNO Q has no Wi-Fi (see tools/README.md). Standard library
only, so the same file runs on the laptop and on the board.

    python3 tcp_relay.py 127.0.0.1 18830 test.mosquitto.org 1883   # laptop
    python3 tcp_relay.py 0.0.0.0 18831 127.0.0.1 18830             # board
"""
import asyncio
import sys


async def pipe(reader, writer):
    try:
        while data := await reader.read(65536):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        writer.close()


async def handle(client_r, client_w, target_host, target_port):
    try:
        server_r, server_w = await asyncio.open_connection(target_host, target_port)
    except OSError as exc:
        print(f"can't reach {target_host}:{target_port}: {exc}", flush=True)
        client_w.close()
        return
    await asyncio.gather(pipe(client_r, server_w), pipe(server_r, client_w))


async def main(listen_host, listen_port, target_host, target_port):
    server = await asyncio.start_server(
        lambda r, w: handle(r, w, target_host, target_port), listen_host, listen_port)
    print(f"relaying {listen_host}:{listen_port} -> {target_host}:{target_port}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    lh, lp, th, tp = sys.argv[1:]
    asyncio.run(main(lh, int(lp), th, int(tp)))
