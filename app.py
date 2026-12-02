import os
from flask import Flask, redirect, request, url_for
from db import Base
import models  # register ORM models
from routes import auth, dashboard, dataset, hasil, preprocessing, rekomendasi, dokumentasi

# Restyle is now the main UI; set NAFINDER_DEFAULT_UI=classic to revert anytime.
DEFAULT_UI_VARIANT = os.getenv('NAFINDER_DEFAULT_UI', 'restyle').strip().lower() or 'restyle'
RESTYLE_PREFIX = '/restyle'


def _wrap_restyle_wsgi(wsgi_app):
    """Route /restyle and /restyle/... cleanly, redirecting to canonical root when restyle is default."""

    def middleware(environ, start_response):
        path = environ.get('PATH_INFO', '/') or '/'
        if path == RESTYLE_PREFIX or path.startswith(RESTYLE_PREFIX + '/'):
            if DEFAULT_UI_VARIANT != 'classic':
                target = path[len(RESTYLE_PREFIX):] or '/'
                qs = environ.get('QUERY_STRING') or ''
                location = f'{target}?{qs}' if qs else target
                start_response('302 Found', [('Location', location), ('Content-Length', '0')])
                return [b'']
            environ['NAFINDER_UI_VARIANT'] = 'restyle'
            base_script = (environ.get('SCRIPT_NAME') or '').rstrip('/')
            environ['SCRIPT_NAME'] = base_script + RESTYLE_PREFIX
            environ['PATH_INFO'] = path[len(RESTYLE_PREFIX):] or '/'
        else:
            environ['NAFINDER_UI_VARIANT'] = (
                'classic' if DEFAULT_UI_VARIANT == 'classic' else 'restyle'
            )
        return wsgi_app(environ, start_response)

    return middleware


def create_app():
    app = Flask(__name__)
    app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-ganti-jadi-acak')
    app.wsgi_app = _wrap_restyle_wsgi(app.wsgi_app)

    aspek_labels = {
        'makanan_minuman': 'Makanan dan Minuman',
        'pelayanan': 'Pelayanan',
        'harga': 'Harga',
        'suasana': 'Suasana',
        'fasilitas_wfc': 'Fasilitas WFC',
        'kebersihan': 'Kebersihan',
    }

    @app.template_filter('format_aspek')
    def format_aspek(value):
        key = str(value or '').strip()
        return aspek_labels.get(key, key.replace('_', ' ').title())

    @app.context_processor
    def inject_ui_variant():
        variant = request.environ.get('NAFINDER_UI_VARIANT', DEFAULT_UI_VARIANT)
        return {
            'ui_variant': variant,
            'is_restyle': variant == 'restyle',
            'default_ui_variant': DEFAULT_UI_VARIANT,
        }

    app.register_blueprint(auth.bp)
    app.register_blueprint(dashboard.bp)
    app.register_blueprint(dataset.bp)
    app.register_blueprint(preprocessing.bp)
    app.register_blueprint(hasil.bp)
    app.register_blueprint(rekomendasi.bp)
    app.register_blueprint(dokumentasi.bp)

    @app.route('/')
    def root():
        return redirect(url_for('dashboard.bantuan'))
    return app

if __name__ == '__main__':
    app=create_app()
    app.run(debug=True,port=5000)
