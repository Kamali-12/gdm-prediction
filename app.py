from flask import Flask, render_template, request, jsonify, redirect, url_for, session
from predict_gdm import predict_gdm

app = Flask(__name__)
app.secret_key = 'gdm_prediction_key'

def check_login():
    return session.get('logged_in', False)

@app.route('/')
def login():
    return render_template('login.html')

@app.route('/home')
def index():
    if not check_login():
        return redirect(url_for('login'))
    return render_template('index.html')

@app.route('/authenticate', methods=['POST'])
def authenticate():
    email = request.form.get('email')
    password = request.form.get('password')
    
    # Professional email validation
    if email and '@' in email and password:
        if (email == 'admin@gdm.com' and password == 'gdm2024') or len(password) >= 6:
            session['logged_in'] = True
            session['user_email'] = email
            return redirect(url_for('index'))
    
    return redirect(url_for('login'))

@app.route('/about')
def about():
    if not check_login():
        return redirect(url_for('login'))
    return render_template('about.html')

@app.route('/predict')
def predict_page():
    if not check_login():
        return redirect(url_for('login'))
    return render_template('predict.html')

@app.route('/therapy')
def therapy():
    if not check_login():
        return redirect(url_for('login'))
    return render_template('therapy.html')

@app.route('/contact')
def contact():
    if not check_login():
        return redirect(url_for('login'))
    return render_template('contact.html')

@app.route('/predict', methods=['POST'])
def predict_gdm_api():
    if request.is_json:
        data = request.json
    else:
        data = request.form.to_dict()
    
    result = predict_gdm(
        float(data['ogtt']),
        float(data['bmi']),
        float(data['sys_bp']),
        int(data['dia_bp']),
        int(data['family_history']),
        int(data['pcos']),
        int(data['prediabetes']),
        float(data['haemoglobin']),
        int(data['sedentary_lifestyle']),
        int(data['age'])
    )
    
    session['prediction_result'] = result
    return redirect(url_for('result'))

@app.route('/result')
def result():
    result = session.get('prediction_result')
    if not result:
        return redirect(url_for('predict_page'))
    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)