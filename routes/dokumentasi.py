"""Halaman dokumentasi rumus dan logika metode."""
from flask import Blueprint, render_template

bp = Blueprint("dokumentasi", __name__, url_prefix="/dokumentasi")


@bp.route("/")
def index():
    return render_template("dokumentasi/index.html")
