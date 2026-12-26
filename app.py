import os, re, io, sqlite3, datetime as dt
from datetime import date
from functools import wraps
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file, abort
from werkzeug.security import generate_password_hash, check_password_hash
from crops import INFO, DEFAULT
from knowledge.crops import CROPS as GUIDANCE_CROPS
from knowledge import compose
from knowledge.karnataka import DISTRICT_KN, SEASON_KN, TYPE_KN
from i18n import UI

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / 'farm.db'
MODEL_PATH = BASE_DIR / 'model.joblib'
DATA_PATH = BASE_DIR / 'data' / 'karnataka_crops.csv'
app = Flask(__name__)
app.secret_key = os.environ.get('FARM_ADVISOR_SECRET', 'replace-this-secret-before-deployment')
app.config['MAX_CONTENT_LENGTH'] = 2 * 1024 * 1024
app.jinja_env.filters['zip_self'] = lambda x: [(i, i) for i in x]

if not MODEL_PATH.exists():
    raise SystemExit("Model file is missing. Run 'python train_model.py' from the farm_advisor folder first.")
model = joblib.load(MODEL_PATH)
data = pd.read_csv(DATA_PATH)
ALIAS = {'VIJAYANAGARA': 'BALLARI'}
NAMES = {'BANGALORE RURAL': 'Bengaluru Rural', 'RAMANAGARA': 'Bengaluru South (Ramanagara)'}
DISTRICTS = sorted([(d, NAMES.get(d, d.title())) for d in set(data.District) | set(ALIAS)], key=lambda x: x[1])
SOILS = ['Red', 'Black', 'Laterite', 'Alluvial', 'Sandy loam']
SEASONS = ['Kharif', 'Rabi', 'Summer', 'Whole Year']
SEASON_LABELS = {
    'Kharif': ('Rainy Season (ಮಳೆಗಾಲ)', 'ಮಳೆಗಾಲ (Rainy Season)'),
    'Rabi': ('Winter Season (ಚಳಿಗಾಲ)', 'ಚಳಿಗಾಲ (Winter Season)'),
    'Summer': ('Summer Season (ಬೇಸಿಗೆ)', 'ಬೇಸಿಗೆ (Summer Season)'),
    'Whole Year': ('Whole Year (ವರ್ಷಪೂರ್ತಿ)', 'ವರ್ಷಪೂರ್ತಿ (Whole Year)')
}
WATER = {'Low (rain-fed)': 1, 'Medium (some irrigation)': 2, 'High (assured irrigation)': 3}

T = {
'en': {'brand':'Farming Advice for Beginners Using AI','home':'Home','dashboard':'Farmer dashboard','welcome':'Welcome','tagline':'Make informed farming decisions with simple, useful guidance.','start':'Get started','name':'Farmer name','phone':'Phone number','continue':'Continue','features':'Choose a service','recommend':'Crop recommendation','calendar':'Crop calendar','guidance':'Farming guidance','expenses':'Expense tracker','district':'District','season':'Season','soil':'Soil type','water':'Water availability','getrec':'Get crop recommendation','days':'Approximate crop duration','sowing':'Sowing date','show':'Show calendar','back':'Back to dashboard','language':'Language','english':'English','kannada':'ಕನ್ನಡ','save':'Save farmer details','profile':'Farmer details','intro':'Select your district, season, soil type and water availability to see suitable crop options.','note':'A match score compares the listed options; it is not a probability of harvest success.','home_desc':'Free farming advice for beginner farmers in Karnataka.','feature_recommend_desc':'Get crop suggestions based on district, season, soil and water availability.','feature_calendar_desc':'View crop stages and estimated dates for field preparation, sowing, growth and harvest.','feature_guidance_desc':'Read detailed, beginner-friendly guidance for day-to-day farm management.','feature_expenses_desc':'Record farm expenses and income, and review monthly totals and profit or loss.','open_feature':'Open feature →','workspace':'FARMER WORKSPACE','choose_service':'Choose one of the services below.','enter_details':'Enter your details to continue to farming services.','mobile_placeholder':'10-digit mobile number','crop':'Crop','cultivation_plan':'Cultivation plan','perennial_note':'This is a perennial crop. Its management follows recurring seasonal activities rather than one short sowing-to-harvest cycle.','common_pests':'Common pests/diseases to monitor:','planning_note':'Planning note:','calendar_intro':'','farm_expenses_income':'Farm expenses and income','expense':'Expense','income':'Income','save':'Save','amount':'Amount ₹','note':'Note','spent':'Spent','monthly_summary':'Monthly summary','month':'Month','history':'History','delete':'Delete','no_entries':'No entries yet. Add your first one above.','profit':'Profit','loss':'Loss','net':'Net','no_crop_records':'No crop records for this district and season. Try another season.','match':'match score','email':'Email address','password':'Password','confirm_password':'Confirm password','create_account':'Create account','login':'Login','register':'Register','already_account':'Already have an account?','new_farmer':'New farmer?','email_step':'First, enter your email address.','continue_email':'Continue','recommendation_history':'Recommendation history','download_pdf':'Download PDF','generated_on':'Generated on','no_history':'No recommendations saved yet.','reason':'Why this crop was suggested','back_to_features':'Back to all four features','login_title':'Farmer login','register_title':'Create your farmer account','email_exists':'An account with this email already exists. Please log in.','bad_login':'Email or password is incorrect.','password_mismatch':'Passwords do not match.','bad_phone':'Enter a valid 10-digit mobile number.','account_created':'Your account was created successfully.','logout':'Logout','crop_categories':'Crop categories','all_crops':'All crops'},
'kn': {'brand':'ಆರಂಭಿಕರಿಗಾಗಿ AI ಕೃಷಿ ಸಲಹೆ','home':'ಮುಖಪುಟ','dashboard':'ರೈತರ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್','welcome':'ಸ್ವಾಗತ','tagline':'ಸರಳ ಮತ್ತು ಉಪಯುಕ್ತ ಮಾಹಿತಿಯೊಂದಿಗೆ ಉತ್ತಮ ಕೃಷಿ ನಿರ್ಧಾರಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳಿ.','start':'ಪ್ರಾರಂಭಿಸಿ','name':'ರೈತರ ಹೆಸರು','phone':'ದೂರವಾಣಿ ಸಂಖ್ಯೆ','continue':'ಮುಂದುವರಿಸಿ','features':'ಸೇವೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ','recommend':'ಬೆಳೆ ಶಿಫಾರಸು','calendar':'ಬೆಳೆ ಕ್ಯಾಲೆಂಡರ್','guidance':'ಕೃಷಿ ಮಾರ್ಗದರ್ಶನ','expenses':'ವೆಚ್ಚ ನಿರ್ವಹಣೆ','district':'ಜಿಲ್ಲೆ','season':'ಋತು','soil':'ಮಣ್ಣಿನ ವಿಧ','water':'ನೀರಿನ ಲಭ್ಯತೆ','getrec':'ಬೆಳೆ ಶಿಫಾರಸು ಪಡೆಯಿರಿ','days':'ಅಂದಾಜು ಬೆಳೆ ಅವಧಿ','sowing':'ಬಿತ್ತನೆ ದಿನಾಂಕ','show':'ಕ್ಯಾಲೆಂಡರ್ ತೋರಿಸಿ','back':'ಡ್ಯಾಶ್‌ಬೋರ್ಡ್‌ಗೆ ಹಿಂತಿರುಗಿ','language':'ಭಾಷೆ','english':'English','kannada':'ಕನ್ನಡ','save':'ರೈತರ ವಿವರಗಳನ್ನು ಉಳಿಸಿ','profile':'ರೈತರ ವಿವರಗಳು','intro':'ಸೂಕ್ತ ಬೆಳೆ ಆಯ್ಕೆಗಳನ್ನು ನೋಡಲು ಜಿಲ್ಲೆ, ಋತು, ಮಣ್ಣಿನ ವಿಧ ಮತ್ತು ನೀರಿನ ಲಭ್ಯತೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ.','note':'ಹೊಂದಾಣಿಕೆ ಅಂಕವು ಆಯ್ಕೆಗಳ ನಡುವಿನ ಹೋಲಿಕೆ ಮಾತ್ರ; ಕೊಯ್ಲಿನ ಯಶಸ್ಸಿನ ಸಂಭವನೀಯತೆ ಅಲ್ಲ.','home_desc':'ಕರ್ನಾಟಕದ ಹೊಸ ರೈತರಿಗೆ ಉಚಿತ ಕೃಷಿ ಸಲಹೆ.','feature_recommend_desc':'ಜಿಲ್ಲೆ, ಹಂಗಾಮು, ಮಣ್ಣು ಮತ್ತು ನೀರಿನ ಲಭ್ಯತೆಯ ಆಧಾರದ ಮೇಲೆ ಬೆಳೆ ಸಲಹೆ ಪಡೆಯಿರಿ.','feature_calendar_desc':'ಭೂಮಿ ಸಿದ್ಧತೆ, ಬಿತ್ತನೆ, ಬೆಳವಣಿಗೆ ಮತ್ತು ಕೊಯ್ಲಿನ ಹಂತಗಳು ಹಾಗೂ ಅಂದಾಜು ದಿನಾಂಕಗಳನ್ನು ನೋಡಿ.','feature_guidance_desc':'ದೈನಂದಿನ ಕೃಷಿ ನಿರ್ವಹಣೆಗೆ ಸರಳ ಮಾರ್ಗದರ್ಶನ ಓದಿ.','feature_expenses_desc':'ಕೃಷಿ ಖರ್ಚು ಮತ್ತು ಆದಾಯ ದಾಖಲಿಸಿ; ತಿಂಗಳ ಮೊತ್ತ, ಲಾಭ ಅಥವಾ ನಷ್ಟ ಪರಿಶೀಲಿಸಿ.','open_feature':'ವಿಭಾಗ ತೆರೆಯಿರಿ →','workspace':'ರೈತರ ಕಾರ್ಯಕ್ಷೇತ್ರ','choose_service':'ಕೆಳಗಿನ ಸೇವೆಗಳಲ್ಲಿ ಒಂದನ್ನು ಆಯ್ಕೆಮಾಡಿ.','enter_details':'ಕೃಷಿ ಸೇವೆಗಳನ್ನು ಮುಂದುವರಿಸಲು ನಿಮ್ಮ ವಿವರಗಳನ್ನು ನಮೂದಿಸಿ.','mobile_placeholder':'10 ಅಂಕೆಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ','crop':'ಬೆಳೆ','cultivation_plan':'ಕೃಷಿ ಯೋಜನೆ','perennial_note':'ಇದು ಬಹುವಾರ್ಷಿಕ ಬೆಳೆ.','common_pests':'ಗಮನಿಸಬೇಕಾದ ಸಾಮಾನ್ಯ ಕೀಟಗಳು / ರೋಗಗಳು:','planning_note':'ಯೋಜನಾ ಸೂಚನೆ:','calendar_intro':'','farm_expenses_income':'ಕೃಷಿ ಖರ್ಚು ಮತ್ತು ಆದಾಯ','expense':'ಖರ್ಚು','income':'ಆದಾಯ','save':'ಉಳಿಸಿ','amount':'ಮೊತ್ತ ₹','note':'ಟಿಪ್ಪಣಿ','spent':'ಖರ್ಚು ಮಾಡಿದ ಮೊತ್ತ','monthly_summary':'ತಿಂಗಳ ಸಾರಾಂಶ','month':'ತಿಂಗಳು','history':'ಹಿಂದಿನ ದಾಖಲೆಗಳು','delete':'ಅಳಿಸಿ','no_entries':'ಇನ್ನೂ ದಾಖಲೆಗಳಿಲ್ಲ.','profit':'ಲಾಭ','loss':'ನಷ್ಟ','net':'ನಿವ್ವಳ','no_crop_records':'ಈ ಜಿಲ್ಲೆ ಮತ್ತು ಹಂಗಾಮಿಗೆ ಬೆಳೆ ದಾಖಲೆಗಳಿಲ್ಲ. ಬೇರೆ ಹಂಗಾಮು ಆಯ್ಕೆಮಾಡಿ.','match':'ಹೊಂದಾಣಿಕೆ ಅಂಕ','email':'ಇಮೇಲ್ ವಿಳಾಸ','password':'ಪಾಸ್‌ವರ್ಡ್','confirm_password':'ಪಾಸ್‌ವರ್ಡ್ ದೃಢೀಕರಿಸಿ','create_account':'ಖಾತೆ ರಚಿಸಿ','login':'ಲಾಗಿನ್','register':'ನೋಂದಣಿ','already_account':'ಈಗಾಗಲೇ ಖಾತೆ ಇದೆಯೇ?','new_farmer':'ಹೊಸ ರೈತರೇ?','email_step':'ಮೊದಲು ನಿಮ್ಮ ಇಮೇಲ್ ವಿಳಾಸ ನಮೂದಿಸಿ.','continue_email':'ಮುಂದುವರಿಸಿ','recommendation_history':'ಶಿಫಾರಸು ಇತಿಹಾಸ','download_pdf':'PDF ಡೌನ್‌ಲೋಡ್','generated_on':'ರಚಿಸಿದ ದಿನಾಂಕ','no_history':'ಇನ್ನೂ ಶಿಫಾರಸುಗಳಿಲ್ಲ.','reason':'ಈ ಬೆಳೆ ಏಕೆ ಸೂಚಿಸಲಾಗಿದೆ','back_to_features':'ನಾಲ್ಕು ಸೇವೆಗಳಿಗೆ ಹಿಂತಿರುಗಿ','login_title':'ರೈತರ ಲಾಗಿನ್','register_title':'ರೈತರ ಖಾತೆ ರಚಿಸಿ','email_exists':'ಈ ಇಮೇಲ್ ಈಗಾಗಲೇ ನೋಂದಾಯಿಸಲಾಗಿದೆ. ದಯವಿಟ್ಟು ಲಾಗಿನ್ ಮಾಡಿ.','bad_login':'ಇಮೇಲ್ ಅಥವಾ ಪಾಸ್‌ವರ್ಡ್ ತಪ್ಪಾಗಿದೆ.','password_mismatch':'ಪಾಸ್‌ವರ್ಡ್‌ಗಳು ಹೊಂದಿಕೆಯಾಗುತ್ತಿಲ್ಲ.','bad_phone':'ಸರಿಯಾದ 10 ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ನಮೂದಿಸಿ.','account_created':'ನಿಮ್ಮ ಖಾತೆ ಯಶಸ್ವಿಯಾಗಿ ರಚಿಸಲಾಗಿದೆ.','logout':'ಲಾಗ್‌ಔಟ್','crop_categories':'ಬೆಳೆ ವರ್ಗಗಳು','all_crops':'ಎಲ್ಲಾ ಬೆಳೆಗಳು'}
}

def tr(key): return T.get(session.get('lang','en'), T['en']).get(key, T['en'].get(key,key))
app.jinja_env.globals['tr'] = tr
GUIDANCE_INDEX = {c['name']: c for c in GUIDANCE_CROPS}

def t(key, **kw):
    pair = UI.get(key, (key, key))
    value = pair[1 if session.get('lang') == 'kn' else 0]
    return value.format(**kw) if kw else value
app.jinja_env.globals['t'] = t

def option_label(value):
    if value in SEASON_LABELS:
        return SEASON_LABELS[value][1 if session.get('lang') == 'kn' else 0]
    if session.get('lang') != 'kn': return value
    soil_map = {'Red':'ಕೆಂಪು ಮಣ್ಣು','Black':'ಕಪ್ಪು ಮಣ್ಣು','Laterite':'ಜಂಬಿಟ್ಟಿಗೆ ಮಣ್ಣು','Alluvial':'ಮೆಕ್ಕಲು ಮಣ್ಣು','Sandy loam':'ಮರಳು ಮಿಶ್ರಿತ ಗೋಡು ಮಣ್ಣು'}
    water_map = {'Low (rain-fed)':'ಕಡಿಮೆ (ಮಳೆಯಾಶ್ರಿತ)','Medium (some irrigation)':'ಮಧ್ಯಮ (ಸ್ವಲ್ಪ ನೀರಾವರಿ)','High (assured irrigation)':'ಹೆಚ್ಚು (ಖಚಿತ ನೀರಾವರಿ)'}
    return DISTRICT_KN.get(value, soil_map.get(value, water_map.get(value, TYPE_KN.get(value,value))))
app.jinja_env.globals['option_label'] = option_label
app.jinja_env.globals.update(
    crop_label=lambda name: (GUIDANCE_INDEX.get(name, {}).get('kn', name) if session.get('lang') == 'kn' else name),
    cname=lambda c: c['kn'] if session.get('lang')=='kn' else c['name'],
    cname2=lambda c: c['name'] if session.get('lang')=='kn' else c['kn'],
    typename=lambda x: TYPE_KN.get(x,x) if session.get('lang')=='kn' else x,
    duration=lambda c: compose.duration_text(c,session.get('lang','en')),
    sowtime=lambda c: compose.sowtime(c,session.get('lang','en')),
    fdate=lambda d: f"{d.day} {UI['MONTHS'][1 if session.get('lang')=='kn' else 0][d.month-1]} {d.year}",
    crop_image=lambda c: url_for('static', filename='crops/' + re.sub(r'[^a-z0-9]+','-',c['name'].lower()).strip('-') + '.svg')
)


def connect_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute('PRAGMA foreign_keys=ON')
    return con

def init_db():
    con = connect_db()
    con.execute('''CREATE TABLE IF NOT EXISTS farmer (
        id INTEGER PRIMARY KEY AUTOINCREMENT, email TEXT NOT NULL UNIQUE COLLATE NOCASE,
        name TEXT NOT NULL, phone TEXT NOT NULL, password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)''')
    con.execute('''CREATE TABLE IF NOT EXISTS entry (
        id INTEGER PRIMARY KEY AUTOINCREMENT, day TEXT, kind TEXT, category TEXT,
        amount REAL, note TEXT, farmer_id INTEGER)''')
    cols = {r['name'] for r in con.execute('PRAGMA table_info(entry)').fetchall()}
    if 'farmer_id' not in cols:
        con.execute('ALTER TABLE entry ADD COLUMN farmer_id INTEGER')
    con.execute('''CREATE TABLE IF NOT EXISTS recommendation (
        id INTEGER PRIMARY KEY AUTOINCREMENT, farmer_id INTEGER NOT NULL,
        created_at TEXT NOT NULL, district TEXT NOT NULL, soil TEXT NOT NULL,
        season TEXT NOT NULL, water TEXT NOT NULL, crop TEXT NOT NULL,
        score REAL NOT NULL, reasons TEXT NOT NULL,
        FOREIGN KEY(farmer_id) REFERENCES farmer(id))''')
    con.execute('CREATE INDEX IF NOT EXISTS idx_entry_farmer_day ON entry(farmer_id,day)')
    con.execute('CREATE INDEX IF NOT EXISTS idx_recommendation_farmer ON recommendation(farmer_id,created_at)')
    con.commit(); con.close()
init_db()

def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if not session.get('farmer_id'):
            flash('Please log in to continue.' if session.get('lang','en')=='en' else 'ಮುಂದುವರಿಸಲು ಲಾಗಿನ್ ಮಾಡಿ.')
            return redirect(url_for('login'))
        return fn(*args, **kwargs)
    return wrapper

@app.context_processor
def inject_user():
    return {'current_farmer': session.get('farmer', {})}

@app.route('/language/<lang>')
def language(lang):
    if lang in ('en','kn'): session['lang'] = lang
    return redirect(request.referrer or url_for('home'))

@app.route('/')
def home():
    if session.get('farmer_id'):
        return redirect(url_for('dashboard'))
    return render_template('home.html')

@app.route('/register', methods=['GET','POST'])
def register():
    if session.get('farmer_id'): return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email = request.form.get('email','').strip().lower()
        if not re.fullmatch(r'[^\s@]+@[^\s@]+\.[^\s@]+', email):
            flash('Enter a valid email address.')
        else:
            con = connect_db(); exists = con.execute('SELECT id FROM farmer WHERE email=?',(email,)).fetchone(); con.close()
            if exists:
                flash(tr('email_exists')); return redirect(url_for('login'))
            session['pending_email'] = email
            return redirect(url_for('complete_registration'))
    return render_template('register.html')

@app.route('/complete-registration', methods=['GET','POST'])
def complete_registration():
    email = session.get('pending_email')
    if not email: return redirect(url_for('register'))
    if request.method == 'POST':
        name = request.form.get('name','').strip()
        phone = ''.join(ch for ch in request.form.get('phone','') if ch.isdigit())
        password = request.form.get('password','')
        confirm = request.form.get('confirm_password','')
        if len(name) < 2 or len(name) > 70:
            flash('Enter a name containing at least 2 characters.')
        elif len(phone) != 10:
            flash(tr('bad_phone'))
        elif len(password) < 8:
            flash('Use a password with at least 8 characters.')
        elif password != confirm:
            flash(tr('password_mismatch'))
        else:
            con = connect_db()
            try:
                cur = con.execute('INSERT INTO farmer(email,name,phone,password_hash) VALUES(?,?,?,?)',
                    (email,name,phone,generate_password_hash(password)))
                con.commit(); farmer_id = cur.lastrowid
            except sqlite3.IntegrityError:
                con.close(); flash(tr('email_exists')); return redirect(url_for('login'))
            con.close()
            session.clear(); session['farmer_id'] = farmer_id
            session['farmer'] = {'name':name,'phone':phone,'email':email}
            flash(tr('account_created'))
            return redirect(url_for('dashboard'))
    return render_template('complete_registration.html', email=email)

@app.route('/login', methods=['GET','POST'])
def login():
    if session.get('farmer_id'): return redirect(url_for('dashboard'))
    if request.method == 'POST':
        email = request.form.get('email','').strip().lower(); password = request.form.get('password','')
        con = connect_db(); farmer = con.execute('SELECT * FROM farmer WHERE email=?',(email,)).fetchone(); con.close()
        if farmer and check_password_hash(farmer['password_hash'], password):
            session.clear(); session['farmer_id'] = farmer['id']
            session['farmer'] = {'name':farmer['name'],'phone':farmer['phone'],'email':farmer['email']}
            return redirect(url_for('dashboard'))
        flash(tr('bad_login'))
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear(); return redirect(url_for('home'))

@app.route('/dashboard')
@login_required
def dashboard(): return render_template('dashboard.html')


def recommend(district, season, soil, water):
    d = ALIAS.get(district, district)
    p = model.predict_proba(pd.DataFrame([[d, season]], columns=['District','Season']))[0]
    grown = set(data[(data.District == d) & (data.Season == season)].Crop)
    out=[]
    for crop, prob in zip(model.classes_, p):
        if crop not in grown: continue
        need, soils, _ = INFO.get(crop, DEFAULT)
        score = prob * (1 if soil in soils else .35) * (1 if need <= WATER[water] else .15)
        notes = [f"{'Suits' if soil in soils else 'Less suited to'} {soil.lower()} soil", 'Water availability is suitable' if need <= WATER[water] else 'This crop may need more water']
        out.append((score,crop,notes))
    out.sort(reverse=True); total=sum(x[0] for x in out) or 1
    return [(c,round(s/total*100,1),n) for s,c,n in out[:5]]

@app.route('/recommendation', methods=['GET','POST'])
@login_required
def recommendation():
    f, results, saved_id = request.form, None, None
    if request.method == 'POST':
        if f.get('district') in dict(DISTRICTS) and f.get('season') in SEASONS and f.get('soil') in SOILS and f.get('water') in WATER:
            results = recommend(f['district'],f['season'],f['soil'],f['water'])
            if results:
                crop, score, notes = results[0]
                con = connect_db()
                cur = con.execute('''INSERT INTO recommendation(farmer_id,created_at,district,soil,season,water,crop,score,reasons)
                    VALUES(?,?,?,?,?,?,?,?,?)''',(session['farmer_id'],dt.datetime.now().isoformat(timespec='seconds'),f['district'],f['soil'],f['season'],f['water'],crop,score,'; '.join(notes)))
                con.commit(); saved_id = cur.lastrowid; con.close()
        else:
            flash('Please select all recommendation inputs.')
    return render_template('recommendation.html', f=f, results=results, saved_id=saved_id,
        districts=DISTRICTS, soils=SOILS, seasons=SEASONS, waters=WATER)

@app.route('/recommendation-history')
@login_required
def recommendation_history():
    con=connect_db(); rows=con.execute('SELECT * FROM recommendation WHERE farmer_id=? ORDER BY id DESC',(session['farmer_id'],)).fetchall(); con.close()
    return render_template('recommendation_history.html', rows=rows)

@app.route('/recommendation/<int:rec_id>/pdf')
@login_required
def recommendation_pdf(rec_id):
    con=connect_db(); row=con.execute('''SELECT r.*, f.name farmer_name FROM recommendation r JOIN farmer f ON f.id=r.farmer_id
        WHERE r.id=? AND r.farmer_id=?''',(rec_id,session['farmer_id'])).fetchone(); con.close()
    if not row: abort(404)
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.enums import TA_CENTER
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
    except ImportError:
        flash('PDF library is missing. Run: pip install reportlab'); return redirect(url_for('recommendation_history'))
    buff=io.BytesIO(); doc=SimpleDocTemplate(buff,pagesize=A4,rightMargin=48,leftMargin=48,topMargin=48,bottomMargin=48)
    styles=getSampleStyleSheet(); styles.add(ParagraphStyle(name='FarmTitle',parent=styles['Title'],textColor=colors.HexColor('#1f4d2e'),alignment=TA_CENTER))
    story=[Paragraph('Farming Advice for Beginners Using AI',styles['FarmTitle']),Spacer(1,10),Paragraph('Crop Recommendation Report',styles['Heading2']),Spacer(1,12)]
    rows=[['Farmer name',row['farmer_name']],['Date and time',row['created_at']],['District',row['district']],['Soil type',row['soil']],['Season',SEASON_LABELS.get(row['season'],(row['season'],))[0].split(' (')[0]],['Water availability',row['water']],['Recommended crop',row['crop']],['Model match score',f"{row['score']:.1f}%"]]
    table=Table(rows,colWidths=[150,320]); table.setStyle(TableStyle([('BACKGROUND',(0,0),(0,-1),colors.HexColor('#eaf2e7')),('GRID',(0,0),(-1,-1),.5,colors.HexColor('#cbd8c7')),('PADDING',(0,0),(-1,-1),8),('VALIGN',(0,0),(-1,-1),'TOP')]))
    story += [table,Spacer(1,16),Paragraph('Why this crop was suggested',styles['Heading3']),Paragraph(row['reasons'],styles['BodyText']),Spacer(1,14),Paragraph('The match score is a relative score among the options considered by the model. It is not a probability of crop success, yield or harvest. Actual results depend on weather, seed variety, soil condition, field management and local conditions.',styles['Italic']),Spacer(1,8),Paragraph('Use this report as a planning aid and confirm crop-specific decisions with your local Raitha Samparka Kendra or agriculture officer.',styles['BodyText'])]
    doc.build(story); buff.seek(0)
    return send_file(buff,as_attachment=True,download_name=f'crop_recommendation_{rec_id}.pdf',mimetype='application/pdf')

@app.route('/calendar')
@login_required
def calendar_index():
    q=request.args.get('type',''); crops=[c for c in GUIDANCE_CROPS if not q or c['type']==q]
    return render_template('crop_grid.html',crops=crops,types=sorted({c['type'] for c in GUIDANCE_CROPS}),q=q,target='calendar_detail',title_key='nav_calendar')

@app.route('/calendar/<path:name>')
@login_required
def calendar_detail(name):
    crop=GUIDANCE_INDEX.get(name)
    if not crop: return redirect(url_for('calendar_index'))
    season=request.args.get('season','Kharif')
    if season not in SEASONS: season='Kharif'
    try: start=date.fromisoformat(request.args.get('start',''))
    except (ValueError,TypeError): start=compose.default_start(crop,season)
    stages=compose.calendar_stages(crop,start,session.get('lang','en'))
    return render_template('calendar.html',crop=crop,season=season,start=start,seasons=SEASONS,stages=stages,ok=compose.season_ok(crop,season) or season=='Whole Year',today=date.today())

@app.route('/guidance')
@login_required
def guidance():
    q=request.args.get('type',''); crops=[c for c in GUIDANCE_CROPS if not q or c['type']==q]
    return render_template('crop_grid.html',crops=crops,types=sorted({c['type'] for c in GUIDANCE_CROPS}),q=q,target='crop_detail',title_key='gd_title')

@app.route('/guidance/<path:name>')
@login_required
def crop_detail(name):
    crop=GUIDANCE_INDEX.get(name)
    if not crop: return redirect(url_for('guidance'))
    return render_template('crop.html',crop=crop,sections=compose.guidance(crop,session.get('lang','en')),
        crop_sp=compose.loc(crop['sp'],session.get('lang','en')),crop_sd=compose.loc(crop['sd'],session.get('lang','en')),
        season=request.args.get('season','Kharif'))

@app.route('/expenses',methods=['GET','POST'])
@login_required
def expenses():
    con,error=connect_db(),None; fid=session['farmer_id']
    if request.method=='POST':
        f=request.form
        try:
            if 'delete' in f:
                con.execute('DELETE FROM entry WHERE id=? AND farmer_id=?',(int(f['delete']),fid))
            else:
                amt=float(f['amount']); kind=f['kind']; day=date.fromisoformat(f['day']).isoformat()
                if not 0<amt<1e10 or kind not in ('Expense','Income'): raise ValueError
                con.execute('INSERT INTO entry(day,kind,category,amount,note,farmer_id) VALUES(?,?,?,?,?,?)',(day,kind,f.get('category','Other'),amt,f.get('note','').strip(),fid))
            con.commit(); con.close(); return redirect(url_for('expenses'))
        except (ValueError,KeyError): error='Enter a valid date and an amount above zero.'
    rows=con.execute('SELECT * FROM entry WHERE farmer_id=? ORDER BY day DESC,id DESC',(fid,)).fetchall()
    months=con.execute("""SELECT substr(day,1,7),SUM(CASE WHEN kind='Expense' THEN amount ELSE 0 END),SUM(CASE WHEN kind='Income' THEN amount ELSE 0 END) FROM entry WHERE farmer_id=? GROUP BY 1 ORDER BY 1 DESC""",(fid,)).fetchall()
    con.close(); spent,earned=sum((m[1] or 0) for m in months),sum((m[2] or 0) for m in months)
    return render_template('expenses.html',rows=rows,months=months,spent=spent,earned=earned,error=error,today=date.today())

@app.errorhandler(404)
def not_found(_): return render_template('error.html',code=404,message='The page or record could not be found.'),404

import os

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port, debug=False)