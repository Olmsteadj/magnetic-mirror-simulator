"""Interactive dashboard for the reusable magnetic-coil/particle simulator.

Run from this folder:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py
"""
from __future__ import annotations
import json
import io
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.constants import e as elementary_charge
from magmirror import (CircularCoil, MagneticSystem, Particle, ELECTRON,
                       PROTON, DEUTERON, ALPHA, initial_velocity, simulate)

st.set_page_config(page_title='Magnetic Mirror | EnM Simulator', layout='wide')
st.title('Magnetic Field & Charged-Particle Simulator')
st.caption('Full 3D Biot–Savart fields for arbitrary circular-coil arrays + numerical Lorentz-force dynamics. Units: SI.')

# The example configuration is a starting point, NEVER embedded in the physics engine.
PRESETS = {"Electron": ELECTRON, "Proton": PROTON, "Deuteron": DEUTERON, "Alpha particle": ALPHA}


def make_coils():
    st.sidebar.header('1 · Coil arrangement')
    layout = st.sidebar.radio('Configuration', ['Symmetric pair', 'Custom coil array'], horizontal=False)
    if layout == 'Symmetric pair':
        radius = st.sidebar.slider('Each coil radius (cm)', 2., 50., 10., 1.)/100
        separation = st.sidebar.slider('Separation (cm)', 2., 150., 30., 1.)/100
        turns = st.sidebar.number_input('Turns per coil', 1, 10000, 100, 1)
        current = st.sidebar.number_input('Current per coil (A)', -1000., 1000., 20., step=1.)
        clearance = st.sidebar.number_input('Filament exclusion radius (mm)', 0.0, 20.0, 1.0, step=0.5)/1000
        if clearance >= radius:
            st.error('Wire clearance must be smaller than radius.'); st.stop()
        coils = [CircularCoil(radius, current, int(turns), (0.,0.,-separation/2), (0.,0.,1.), clearance),
                 CircularCoil(radius, current, int(turns), (0.,0., separation/2), (0.,0.,1.), clearance)]
    else:
        st.sidebar.caption('Any number of circular coils, arbitrary centers and orientation vectors. Negative current reverses field.')
        count = st.sidebar.number_input('Number of coils', 1, 8, 2)
        coils = []
        for i in range(int(count)):
            with st.sidebar.expander(f'Coil {i+1}', expanded=i==0):
                r = st.number_input('Radius (cm)', 1., 100., 10., key=f'r{i}')/100
                I = st.number_input('Current (A)', -1000., 1000., 20., key=f'I{i}')
                n = st.number_input('Turns', 1, 20000, 100, key=f'n{i}')
                x = st.number_input('x center (cm)', -200., 200., 0., key=f'x{i}')/100
                y = st.number_input('y center (cm)', -200., 200., 0., key=f'y{i}')/100
                z_default = -15. if i == 0 else (15. if i == 1 else 0.)
                z = st.number_input('z center (cm)', -200., 200., z_default, key=f'z{i}')/100
                nx = st.number_input('Normal x', -1., 1., 0., key=f'nx{i}')
                ny = st.number_input('Normal y', -1., 1., 0., key=f'ny{i}')
                nz = st.number_input('Normal z', -1., 1., 1., key=f'nz{i}')
                wc = st.number_input('Wire clearance (mm)', 0., 20., 1., key=f'wc{i}')/1000
                if wc >= r or np.linalg.norm([nx,ny,nz]) == 0:
                    st.error('Invalid radius, normal, or wire clearance.'); st.stop()
                coils.append(CircularCoil(r,I,int(n),(x,y,z),(nx,ny,nz),wc))
    return coils, layout


coils, layout = make_coils()
system = MagneticSystem(tuple(coils))
st.sidebar.header('2 · Particle and launch')
ptype = st.sidebar.selectbox('Particle', list(PRESETS)+['Custom'])
if ptype == 'Custom':
    mass = st.sidebar.number_input('Mass (kg)', 1e-32, 1e-20, 9.1093837e-31, format='%.7e')
    charge_units = st.sidebar.number_input('Charge (units of e)', -100.,100.,-1.,step=1.)
    particle = Particle('custom', mass, charge_units*elementary_charge)
else:
    particle = PRESETS[ptype]
energy_ev = st.sidebar.number_input('Initial kinetic energy (eV)', 0.0001, 1_000_000., 10., step=1., format='%.4f')
pitch = st.sidebar.slider('Pitch angle to local +B (degrees)', 0., 180., 55., 1.)
phase = st.sidebar.slider('Gyro phase (degrees)', 0., 360., 0., 5.)
x0 = st.sidebar.number_input('Launch x (mm)', -200.,200.,2.,step=1.)/1000
y0 = st.sidebar.number_input('Launch y (mm)', -200.,200.,0.,step=1.)/1000
z0 = st.sidebar.number_input('Launch z (mm)', -2000.,2000.,0.,step=5.)/1000
initial_pos = np.array([x0, y0, z0])
st.sidebar.header('3 · Solver')
duration_us = st.sidebar.number_input('Simulated duration (microseconds)', 0.01, 100., 0.9, step=0.1)
samples = st.sidebar.slider('Output samples', 100, 3000, 900, 100)
st.sidebar.caption('Orbit calculation uses a numerical ODE solver; the analytical mirror prediction is an approximation.')

try:
    B_launch = system.field(initial_pos)
    v0 = initial_velocity(particle, energy_ev, pitch, B_launch, phase)
except (ValueError, ZeroDivisionError) as exc:
    st.error(str(exc)); st.stop()

# Snapshot of all input parameters (can be versioned or shared as a plain JSON file).
scene = {
    'coils': [dict(radius_m=c.radius_m,current_a=c.current_a,turns=c.turns,
              center_m=list(c.center_m),normal=list(c.normal),wire_clearance_m=c.wire_clearance_m) for c in coils],
    'particle': {'name':particle.name,'mass_kg':particle.mass_kg,'charge_c':particle.charge_c},
    'energy_ev':energy_ev,'pitch_deg':pitch,'gyro_phase_deg':phase,
    'position_m':initial_pos.tolist(),'velocity_m_s':v0.tolist(),
    'duration_s':duration_us*1e-6,'samples':samples
}
with st.sidebar:
    st.download_button('Download this configuration (JSON)', json.dumps(scene,indent=2), 'magnetic_system_config.json', 'application/json')

# Field map (general cross-section y=0). Avoid the filament singularity by masking its clearance zone.
@st.cache_data(show_spinner=False)
def field_map(scene_string, span, resolution):
    payload=json.loads(scene_string)
    cs=tuple(CircularCoil(**c) for c in payload['coils'])
    sys=MagneticSystem(cs)
    xx=np.linspace(-span,span,resolution)
    zz=np.linspace(-span,span,resolution)
    XX,ZZ=np.meshgrid(xx,zz)
    points=np.stack([XX.ravel(),np.zeros(XX.size),ZZ.ravel()],axis=1)
    B=sys.field(points,check_clearance=False)
    mag=np.linalg.norm(B,axis=1)
    for coil in cs:
        mask=coil.closest_wire_distance(points)<max(coil.wire_clearance_m,0.001*coil.radius_m)
        mag[mask]=np.nan
    return xx,zz,mag.reshape(XX.shape)*1e3


span = max(0.12, max(float(np.linalg.norm(c.center_m))+c.radius_m for c in coils)*1.4)
zaxis=np.linspace(-span,span,501)
try:
    axial_fields=system.axial_profile(zaxis)
    axial_B=np.linalg.norm(axial_fields,axis=1)
except ValueError as exc:
    st.error(f'Field on global z-axis is undefined near a coil wire: {exc}'); st.stop()

B0mag=np.linalg.norm(B_launch)
gyro_omega=abs(particle.charge_c)*B0mag/particle.mass_kg
v_perp=np.linalg.norm(v0)*np.sin(np.deg2rad(pitch))
rlarmor=(particle.mass_kg*v_perp/(abs(particle.charge_c)*B0mag)) if gyro_omega>0 else float('inf')

c1,c2,c3,c4=st.columns(4)
c1.metric('Launch |B|',f'{B0mag*1e3:.4g} mT')
c2.metric('Cyclotron period',f'{2*np.pi/gyro_omega*1e9:.4g} ns' if gyro_omega else 'N/A')
c3.metric('Larmor radius',f'{rlarmor*1e3:.4g} mm' if np.isfinite(rlarmor) else 'N/A')
c4.metric('Particle speed',f'{np.linalg.norm(v0):.3g} m/s')

col1,col2=st.columns([1.15,1.])
with col1:
    st.subheader('Magnetic field cross-section · y = 0')
    try:
        gx,gz,field_mT=field_map(json.dumps({'coils':scene['coils']}),span,95)
        fig=go.Figure(go.Heatmap(x=gz*100,y=gx*100,z=field_mT.T,colorscale='Viridis',colorbar=dict(title='|B| mT')))
        # horizontal: z, vertical: x; draw projected rings as lines at coil z for coaxial case
        for i,coil in enumerate(coils):
            cc=np.asarray(coil.center_m)
            if np.allclose(coil.axis,[0,0,1]) or np.allclose(coil.axis,[0,0,-1]):
                fig.add_trace(go.Scatter(x=[cc[2]*100]*2,y=[(cc[0]-coil.radius_m)*100,(cc[0]+coil.radius_m)*100],
                                         mode='lines+markers',line=dict(color='white',width=3),name=f'Coil {i+1}'))
        fig.update_layout(xaxis_title='z (cm)',yaxis_title='x (cm)',height=420,margin=dict(l=10,r=10,t=20,b=10),
                          yaxis=dict(scaleanchor='x',scaleratio=1))
        st.plotly_chart(fig,use_container_width=True)
    except ValueError as exc:
        st.warning(f'Field map unavailable: {exc}')
with col2:
    st.subheader('Field along the global z-axis')
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=zaxis*100,y=axial_B*1e3,mode='lines',name='|B|'))
    fig.add_vline(x=initial_pos[2]*100,line_dash='dash',line_color='gray')
    fig.update_layout(xaxis_title='z (cm)',yaxis_title='|B| (mT)',height=420,
                      margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(fig,use_container_width=True)
    st.caption('This global-axis plot is most useful for coaxial coil arrangements. For tilted coils, it is just a chosen cross-section.')

# Optional mirror-angle estimate, only for centered, equally aligned/signed coaxial pair.
coax_pair = (len(coils)==2 and
             all(abs(c.center_m[0])<1e-10 and abs(c.center_m[1])<1e-10 for c in coils) and
             all(np.allclose(c.axis,[0,0,1]) for c in coils) and
             coils[0].current_a*coils[1].current_a>0 and
             abs(coils[0].center_m[2]+coils[1].center_m[2]) < 1e-10 and
             abs(initial_pos[2])<1e-10 and abs(initial_pos[0])<0.15*min(c.radius_m for c in coils) and
             abs(initial_pos[1])<0.15*min(c.radius_m for c in coils))
if coax_pair:
    central_B=float(np.linalg.norm(system.field([0,0,0])))
    halfspan=max(abs(c.center_m[2]) for c in coils)
    z_bottle=np.linspace(-halfspan,halfspan,501)
    bs=np.linalg.norm(system.axial_profile(z_bottle),axis=1)
    bmax=float(np.max(bs))
    if bmax>central_B*(1+1e-4):
        critical=np.rad2deg(np.arcsin(np.sqrt(central_B/bmax)))
        st.info(f'Adiabatic near-axis mirror estimate: Bmax/Bcenter = {bmax/central_B:.3f}, '
                f'critical pitch angle = {critical:.2f}°. The full Lorentz trajectory below is the real test. '
                f'Near-axis adiabatic approximation is more reliable when the gyroradius is small compared with the coil dimensions.')
    else:
        st.warning('No center-field minimum between coils: this configuration does not produce a conventional axial mirror.')
else:
    st.caption('The simple mirror-angle formula is intentionally disabled for general or off-axis arrangements; run the full orbit solver below.')

st.subheader('Full three-dimensional particle trajectory')
run=st.button('Run / update Lorentz simulation',type='primary')
if run or 'last_result' in st.session_state:
    if run:
        try:
            with st.spinner('Integrating the Lorentz-force equations...'):
                tr=simulate(system,particle,initial_pos,v0,duration_us*1e-6,samples=int(samples))
            st.session_state['last_result']=(scene,tr)
        except (ValueError,FloatingPointError) as exc:
            st.error(str(exc))
    if 'last_result' in st.session_state:
        saved,trajectory=st.session_state['last_result']
        if saved!=scene:
            st.warning('Controls changed since the last run. Press Run to recompute the trajectory.')
        st.caption(f'Status: {trajectory.status} | {trajectory.integrator_message}')
        fig3=go.Figure()
        for i,coil_data in enumerate(saved['coils']):
            coil=CircularCoil(**coil_data)
            curve=coil.wire_curve()
            fig3.add_trace(go.Scatter3d(x=curve[:,0]*100,y=curve[:,1]*100,z=curve[:,2]*100,
                     mode='lines',line=dict(width=7),name=f'Coil {i+1}'))
        xyz=trajectory.position_m*100
        fig3.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='lines',
                          line=dict(color=trajectory.t_s*1e6,colorscale='Turbo',width=5,
                                    colorbar=dict(title='Time (μs)')),name='Particle trajectory'))
        fig3.add_trace(go.Scatter3d(x=[xyz[0,0]],y=[xyz[0,1]],z=[xyz[0,2]],mode='markers',
                                   marker=dict(size=5,color='limegreen'),name='Launch point'))
        fig3.update_layout(height=620,scene=dict(xaxis_title='x (cm)',yaxis_title='y (cm)',zaxis_title='z (cm)',aspectmode='data'),
                           margin=dict(l=0,r=0,t=0,b=0),legend=dict(orientation='h'))
        st.plotly_chart(fig3,use_container_width=True)
        left,right=st.columns(2)
        with left:
            figz=go.Figure(go.Scatter(x=trajectory.t_s*1e6,y=trajectory.position_m[:,2]*100,mode='lines',name='z(t)'))
            figz.update_layout(xaxis_title='Time (μs)',yaxis_title='Particle z (cm)',height=300,margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(figz,use_container_width=True)
        with right:
            figk=go.Figure(go.Scatter(x=trajectory.t_s*1e6,y=trajectory.kinetic_energy_j/elementary_charge,mode='lines',name='K(t)'))
            figk.update_layout(xaxis_title='Time (μs)',yaxis_title='Kinetic energy (eV)',height=300,margin=dict(l=10,r=10,t=10,b=10))
            st.plotly_chart(figk,use_container_width=True)
        st.metric('Maximum relative kinetic-energy drift', f'{trajectory.fractional_energy_drift:.2e}')
        if trajectory.fractional_energy_drift > 1e-4 and all(c['current_a'] == c['current_a'] for c in saved['coils']):
            st.warning('Large kinetic-energy drift: tighten tolerances / shorten the duration before trusting conclusions.')
        table=pd.DataFrame({'time_s':trajectory.t_s,
                'x_m':trajectory.position_m[:,0],'y_m':trajectory.position_m[:,1],'z_m':trajectory.position_m[:,2],
                'vx_m_s':trajectory.velocity_m_s[:,0],'vy_m_s':trajectory.velocity_m_s[:,1],'vz_m_s':trajectory.velocity_m_s[:,2],
                'B_x_T':trajectory.magnetic_b_t[:,0],'B_y_T':trajectory.magnetic_b_t[:,1],
                'B_z_T':trajectory.magnetic_b_t[:,2],
                'kinetic_energy_eV':trajectory.kinetic_energy_j/elementary_charge})
        st.download_button('Download trajectory data (CSV)',table.to_csv(index=False).encode('utf-8'),
                           'magnetic_trajectory.csv','text/csv')
else:
    st.caption('Adjust parameters, then press the Run button. The field plots above update immediately.')

st.divider()
st.markdown('''**Model limitations:** ideal filament coils and static fields; test-particle approach, no inter-particle collisions,
self-fields, radiation losses, or relativistic dynamics. A magnetic mirror can lose particles radially even when a
1D adiabatic pitch-angle calculation predicts reflection. The code halts if a particle reaches a wire exclusion zone.
Always compare field size to Larmor radius before using the adiabatic mirror estimate.''')
