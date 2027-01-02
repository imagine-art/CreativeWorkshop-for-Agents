"""c2pa-python provider: sign and verify C2PA Content Credentials offline."""
import datetime
import json
import mimetypes
import os
import struct
import sys

import c2pa
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

_MIME_MAP = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "webp": "image/webp",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "gif": "image/gif",
    "svg": "image/svg+xml",
    "pdf": "application/pdf",
    "mp4": "video/mp4",
    "mov": "video/quicktime",
    "mp3": "audio/mpeg",
    "wav": "audio/wav",
}


# A file can name a web address for its credentials or for a certificate check. Opening it would tell a
# stranger who looked at the file and when, and could reach addresses inside the person's own network.
_OFFLINE = {"verify": {"remote_manifest_fetch": False, "ocsp_fetch": False}}
_REMOTE = "Remote: must fetch remote manifests from url "


def _offline():
    return c2pa.Context.builder().with_settings(c2pa.Settings.from_dict(_OFFLINE)).build()


def _mime_for(path):
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext in _MIME_MAP:
        return _MIME_MAP[ext], ext
    guessed, _ = mimetypes.guess_type(path)
    return guessed or "application/octet-stream", ext or "bin"


def _actual_ext(path):
    with open(path, "rb") as f:
        head = f.read(12)
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    return None


def _ephemeral_cert_and_key():
    now = datetime.datetime.now(datetime.timezone.utc)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "CreativeWorkshop"),
        x509.NameAttribute(NameOID.COMMON_NAME, "CreativeWorkshop Local Root CA"),
    ])
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=True, path_length=1), critical=True)
        .add_extension(ca_ski, critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=True,
                crl_sign=True, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )

    leaf_key = ec.generate_private_key(ec.SECP256R1())
    leaf_name = x509.Name([
        x509.NameAttribute(NameOID.ORGANIZATION_NAME, "CreativeWorkshop"),
        x509.NameAttribute(NameOID.COMMON_NAME, "CreativeWorkshop Local Signer"),
    ])
    leaf_ski = x509.SubjectKeyIdentifier.from_public_key(leaf_key.public_key())
    leaf_cert = (
        x509.CertificateBuilder()
        .subject_name(leaf_name)
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(leaf_ski, critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True, content_commitment=False, key_encipherment=False,
                data_encipherment=False, key_agreement=False, key_cert_sign=False,
                crl_sign=False, encipher_only=False, decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.EMAIL_PROTECTION]), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    cert_chain = (
        leaf_cert.public_bytes(serialization.Encoding.PEM)
        + ca_cert.public_bytes(serialization.Encoding.PEM)
    )
    key_pem = leaf_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    return cert_chain, key_pem


def _signing_key(key_pem, cert_chain):
    """The signing method that fits a private key, and the key in the one form the signer reads."""
    try:
        key = serialization.load_pem_private_key(key_pem, password=None)
    except TypeError as exc:
        raise ValueError("the private key has a password; save a copy of it without one for key_path") from exc
    except ValueError as exc:
        raise ValueError("key_path does not hold a private key in PEM form") from exc
    try:
        cert = x509.load_pem_x509_certificate(cert_chain)
    except ValueError as exc:
        raise ValueError("cert_path does not hold a certificate in PEM form") from exc
    plain = (serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
    if key.public_key().public_bytes(*plain) != cert.public_key().public_bytes(*plain):
        raise ValueError("the private key does not belong to the first certificate in cert_path")
    curves = {"secp256r1": b"es256", "secp384r1": b"es384", "secp521r1": b"es512"}
    if isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.name in curves:
        alg = curves[key.curve.name]
    elif isinstance(key, ed25519.Ed25519PrivateKey):
        alg = b"ed25519"
    elif isinstance(key, rsa.RSAPrivateKey) and key.key_size >= 2048:
        alg = b"ps256"
    else:
        raise ValueError("Content Credentials need an RSA key of at least 2048 bits, an Ed25519 key, "
                         "or an elliptic curve key of type P-256, P-384 or P-521")
    return alg, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                  serialization.NoEncryption())


def _made_with(manifest):
    """Who made the claim. Version 2 of the C2PA claim keeps this in a list, version 1 in one text."""
    names = [str(entry["name"]) for entry in manifest.get("claim_generator_info") or [] if entry.get("name")]
    return ", ".join(names) or manifest.get("claim_generator")


def _verdict(raw, manifest):
    """Whether the credentials hold, who signed them and what is wrong. Anyone can make a valid
    signature with a certificate of their own, so `valid` never says that the signer is known."""
    state = raw.get("validation_state")
    signature = manifest.get("signature_info") or {}
    problems = []
    for item in raw.get("validation_status") or []:
        code = str(item.get("code"))
        if code == "signingCredential.untrusted":
            continue
        # assertion.dataHash, bmffHash and boxesHash are fingerprints of the file itself
        changed = code.startswith("assertion.") and code.endswith("Hash.mismatch")
        problem = "the file was changed after it was signed" if changed else str(item.get("explanation") or code)
        if problem not in problems:
            problems.append(problem)
    return {
        "status": "present" if state in ("Valid", "Trusted") else "invalid",
        "valid": state in ("Valid", "Trusted"),
        "trusted": state == "Trusted",
        "signer_name": signature.get("common_name"),
        "organization": signature.get("issuer"),
        "problems": problems,
    }


def _png_props(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n" and len(head) >= 24:
        w, h = struct.unpack(">II", head[16:24])
        return {"width": w, "height": h}
    return {"bytes": os.path.getsize(path)}


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["file"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]
    mime, ext = _mime_for(src)

    if cap == "media.provenance.verify@1":
        payload = {"has_manifest": False, "status": "no_manifest", "valid": False, "trusted": False,
                   "active_manifest": None, "validation_status": []}
        try:
            with open(src, "rb") as stream:
                with c2pa.Reader(mime, stream, context=_offline()) as reader:
                    raw = json.loads(reader.json())
            active_id = raw.get("active_manifest")
            active = (raw.get("manifests") or {}).get(active_id) if active_id else None
            if active:
                payload = {
                    "has_manifest": True,
                    **_verdict(raw, active),
                    "active_manifest": active_id,
                    "title": active.get("title"),
                    "claim_generator": _made_with(active),
                    "assertions": [a.get("label") for a in active.get("assertions") or []],
                    "validation_status": raw.get("validation_status") or [],
                }
        except c2pa.C2paError.ManifestNotFound:
            pass
        except c2pa.C2paError as exc:
            if not str(exc).startswith(_REMOTE):
                raise
            # Say where the credentials are, so the person can decide whether to open the address.
            payload.update(status="remote_manifest", remote_manifest_url=str(exc)[len(_REMOTE):].strip())
        out = os.path.join(out_dir, "provenance.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        props = {key: payload[key] for key in ("has_manifest", "status", "valid", "trusted")}
        if payload["status"] == "invalid":
            reason = "; ".join(payload["problems"]) or "the credentials could not be validated"
            props["warnings"] = [f"Do not rely on these Content Credentials, they did not pass validation: {reason}"]
        return {"outputs": {"report": {"path": out, "format": "json", "props": props}}}

    if cap == "media.provenance.sign@1":
        actual = _actual_ext(src)
        if actual and _MIME_MAP[actual] != mime:  # e.g. a JPEG saved as .png
            mime, ext = _MIME_MAP[actual], actual
        cert_path = str(s.get("cert_path", "")).strip()
        key_path = str(s.get("key_path", "")).strip()
        if bool(cert_path) != bool(key_path):
            raise ValueError("provide cert_path and key_path together or leave both empty")
        if cert_path and key_path:
            with open(cert_path, "rb") as f:
                cert_chain = f.read()
            with open(key_path, "rb") as f:
                key_pem = f.read()
            ephemeral = False
        else:
            cert_chain, key_pem = _ephemeral_cert_and_key()
            ephemeral = True

        act = str(s.get("action", "c2pa.created")).strip() or "c2pa.created"
        created_action = {
            "action": "c2pa.created",
            "digitalSourceType": "http://cv.iptc.org/newscodes/digitalsourcetype/digitalCreation",
        }
        if act == "c2pa.created":
            actions = [created_action]
        elif act == "c2pa.opened":
            actions = [{"action": "c2pa.opened", "parameters": {"ingredientIds": ["source"]}}]
        else:
            actions = [created_action, {"action": act}]
        manifest_def = {
            "claim_generator_info": [{"name": str(s.get("claim_by") or "").strip() or "CreativeWorkshop"}],
            "title": str(s.get("title", "Signed Asset")),
            "format": mime,
            "assertions": [
                {
                    "label": "c2pa.actions",
                    "data": {"actions": actions},
                }
            ],
        }
        alg, key_pem = _signing_key(key_pem, cert_chain)
        signer_info = c2pa.C2paSignerInfo(
            alg=alg,
            sign_cert=cert_chain,
            private_key=key_pem,
            ta_url=None,
        )
        out = os.path.join(out_dir, f"signed.{ext}")
        with c2pa.Signer.from_info(signer_info) as signer:
            with c2pa.Builder(manifest_def, context=_offline()) as builder:
                if act == "c2pa.opened":  # must point at the file that was opened
                    ingredient = {"relationship": "parentOf", "label": "source", "title": os.path.basename(src)}
                    with open(src, "rb") as parent:
                        builder.add_ingredient(ingredient, mime, parent)
                with open(src, "rb") as src_stream, open(out, "wb+") as dst_stream:
                    builder.sign(signer, mime, src_stream, dst_stream)
        props = _png_props(out) if ext == "png" else {"bytes": os.path.getsize(out)}
        props["ephemeral_cert"] = ephemeral
        return {"outputs": {"file": {"path": out, "format": ext, "props": props}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'c2pa-python', "upstream_version": '0.39.2', "bindings": ['media.provenance.verify@1', 'media.provenance.sign@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "c2pa-python.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
