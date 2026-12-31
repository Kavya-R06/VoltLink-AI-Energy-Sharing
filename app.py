import streamlit as st
import numpy as np, pandas as pd
rng=np.random.default_rng(42); n=3000
cap=rng.choice([24,30,40,50,60,75],n); soc=rng.uniform(15,100,n)
dist=rng.uniform(5,180,n); speed=rng.uniform(20,90,n)
temp=rng.uniform(10,45,n); health=rng.uniform(65,100,n)
traffic=rng.choice([0,1,2],n); age=rng.integers(0,9,n)
rate=.15+.001*(speed-45)+.0009*abs(temp-24)+.012*traffic+rng.normal(0,.008,n)
df=pd.DataFrame(dict(capacity_kwh=cap,soc_pct=soc,distance_km=dist,avg_speed_kmh=speed,temperature_c=temp,health_pct=health,traffic_level=traffic,vehicle_age_years=age))
df['trip_energy_kwh']=np.round(np.maximum(.1,dist*rate),3)

vehicles=pd.DataFrame({'vehicle_id': ['EV01', 'EV02', 'EV03', 'EV04', 'EV05', 'EV06', 'EV07', 'EV08'], 'latitude': [12.9716, 12.9352, 12.925, 13.0067, 12.998, 12.9121, 13.0358, 12.9553], 'longitude': [77.5946, 77.6245, 77.5938, 77.569, 77.607, 77.6446, 77.597, 77.585], 'capacity_kwh': [40, 60, 30, 50, 75, 40, 60, 30], 'soc_pct': [85, 42, 92, 65, 30, 78, 95, 55], 'health_pct': [94, 87, 96, 91, 72, 90, 98, 84], 'available': [1, 1, 1, 1, 1, 0, 1, 1]})

df.head()
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
features=['capacity_kwh','soc_pct','distance_km','avg_speed_kmh','temperature_c','health_pct','traffic_level','vehicle_age_years']
Xtr,Xte,ytr,yte=train_test_split(df[features],df.trip_energy_kwh,test_size=.2,random_state=42)
model=RandomForestRegressor(n_estimators=150,random_state=42,n_jobs=-1,min_samples_leaf=2)
model.fit(Xtr,ytr)
pred=model.predict(Xte)
print('MAE:',round(mean_absolute_error(yte,pred),3),'kWh')
print('R²:',round(r2_score(yte,pred),3))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from math import radians,sin,cos,asin,sqrt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
import tempfile, os
plt.rcParams.update({'figure.facecolor':'#101827','axes.facecolor':'#101827','text.color':'#e6edf7','axes.labelcolor':'#e6edf7','xtick.color':'#a9b8d0','ytick.color':'#a9b8d0','axes.edgecolor':'#53617a'})
def km(a,b,c,d):
    p,q=radians(a),radians(c); dp=q-p; dl=radians(d-b)
    return 6371*2*asin(min(1,sqrt(sin(dp/2)**2+cos(p)*cos(q)*sin(dl/2)**2)))*1.3
def chart(title):
    f,a=plt.subplots(figsize=(6,3.3)); a.set_title(title,loc='left',color='#e6edf7',fontsize=13); a.grid(alpha=.16); return f,a
def analyze(vehicle,trip,speed,temp,traffic):
    v=vehicles[vehicles.vehicle_id==vehicle].iloc[0]
    def predict(d):
        x=pd.DataFrame([[v.capacity_kwh,v.soc_pct,d,speed,temp,v.health_pct,traffic,2]],columns=features)
        return float(model.predict(x)[0])
    ds=np.linspace(0,trip,25); energy=np.array([0]+[predict(d) for d in ds[1:]])
    start=v.capacity_kwh*v.soc_pct/100; reserve=.1*v.capacity_kwh
    deficit=max(0,energy[-1]+reserve-start)
    candidates=[]
    for _,d in vehicles.iterrows():
        if d.vehicle_id==vehicle or not d.available or d.soc_pct<75 or d.health_pct<80: continue
        distance=km(v.latitude,v.longitude,d.latitude,d.longitude)
        if distance>30: continue
        offer=max(0,min(10,d.capacity_kwh*(d.soc_pct-50)/100))
        if offer>0: candidates.append((distance,d,offer))
    candidates.sort(key=lambda z:z[0])
    selected=[]; received=0
    for distance,d,offer in candidates:
        take=min(offer,max(0,deficit-received))
        if take>0: selected.append((distance,d,take)); received+=take
    final=(start+received-energy[-1])/v.capacity_kwh*100
    status='SUFFICIENT ENERGY' if final>=10 else 'RECHARGE REQUIRED'
    summary=f"## {vehicle} · {status}\n### {v.soc_pct:.0f}% current battery  |  {energy[-1]:.1f} kWh predicted trip energy  |  {received:.1f} kWh simulated sharing\nEstimated final SOC: {final:.1f}% · Sample battery health: {v.health_pct}%"
    f1,a=chart('Predicted battery level vs trip distance')
    a.plot(ds,100*(start-energy)/v.capacity_kwh,color='#45d9ff',lw=3,label='Without sharing')
    a.plot(ds,100*(start+received-energy)/v.capacity_kwh,color='#5de2a2',lw=2,ls='--',label='With simulated sharing')
    a.axhline(10,color='#ffb65b',ls=':',label='10% reserve'); a.set(xlabel='Distance (km)',ylabel='SOC (%)'); a.legend(fontsize=8); f1.tight_layout()
    f2,a=chart('Nearby donor matching · estimated road km')
    if selected:
        a.barh([d.vehicle_id for _,d,_ in selected],[z for z,_,_ in selected],color='#8b7cff')
    else: a.text(.5,.5,'No donor required or eligible',ha='center',transform=a.transAxes)
    a.set_xlabel('Estimated distance (km)'); f2.tight_layout()
    f3,a=chart('Route proximity · schematic, not navigation')
    a.scatter(v.longitude,v.latitude,s=160,c='#45d9ff',label=vehicle)
    for z,d,t in selected:
        a.plot([v.longitude,d.longitude],[v.latitude,d.latitude],color='#8b7cff',ls='--')
        a.scatter(d.longitude,d.latitude,s=90,c='#5de2a2')
        a.annotate(d.vehicle_id,(d.longitude,d.latitude),color='white')
    a.set(xlabel='Longitude',ylabel='Latitude'); a.legend(); f3.tight_layout()
    f4,a=chart('Battery health · sample value')
    a.barh(['SOH'],[v.health_pct],color='#5de2a2' if v.health_pct>=80 else '#ffb65b'); a.set_xlim(0,100); a.set_xlabel('Health (%)'); f4.tight_layout()
    security='### Simulated eligibility checks\n'+''.join(f"- {d.vehicle_id}: available, SOC {d.soc_pct}%, sample health {d.health_pct}% — eligible" for _,d,_ in selected)
    security+='\n\nNo real login, vehicle identity verification, sensor validation or transfer authorization is implemented.'
    rows=pd.DataFrame([(d.vehicle_id,round(z,2),round(t,2)) for z,d,t in selected],columns=['Vehicle','Road estimate km','Simulated kWh'])
    fd,path=tempfile.mkstemp(suffix='.pdf'); os.close(fd)
    c=canvas.Canvas(path,pagesize=A4); y=800
    for line in ['AI EV ENERGY SHARING REPORT',vehicle,status,f'Trip: {trip} km | Energy: {energy[-1]:.2f} kWh',f'Initial SOC: {v.soc_pct}% | Final SOC: {final:.1f}%',f'Sample SOH: {v.health_pct}% | Simulated transfer: {received:.2f} kWh','Synthetic data; no actual vehicle energy transfer.']+[f'{d.vehicle_id}: {z:.1f} km, {t:.2f} kWh' for z,d,t in selected]:
        c.drawString(40,y,line); y-=25
    c.save()
    return summary,f1,rows,f2,f3,f4,security,path

import streamlit as st
st.set_page_config(page_title='VoltLink AI',layout='wide')
st.title('⚡ VoltLink AI')
st.subheader('Intelligent EV energy-sharing command center')
st.caption('Synthetic fleet · AI predictions · simulated transfers. No real battery transfer or live GPS.')
@st.cache_resource
def get_model():
    return model
model=get_model()
a,b,c=st.columns(3)
vehicle=a.selectbox('Select vehicle',vehicles.vehicle_id.tolist(),index=4)
trip=a.slider('Trip distance (km)',5,180,150)
speed=b.slider('Average speed (km/h)',20,90,50)
temp=c.slider('Temperature (°C)',10,45,28)
traffic=c.selectbox('Traffic level',[0,1,2],index=1)
if st.button('⚡ Analyze fleet and generate insights',type='primary') or 'result' not in st.session_state:
    st.session_state.result=analyze(vehicle,trip,speed,temp,traffic)
summary,p1,table,p2,p3,p4,security,report=st.session_state.result
st.markdown(summary)
tabs=st.tabs(['AI battery prediction','Vehicle matching','Route intelligence','Battery health & security','Energy report'])
with tabs[0]: st.pyplot(p1)
with tabs[1]:
    st.dataframe(table)
    st.pyplot(p2)
with tabs[2]:
    st.pyplot(p3)
    st.caption('Dashed lines indicate schematic donor connections, not actual driving routes.')
with tabs[3]:
    st.pyplot(p4)
    st.markdown(security)
with tabs[4]:
    with open(report,'rb') as f: st.download_button('Download energy report (PDF)',f,'voltlink_report.pdf','application/pdf')
