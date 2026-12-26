"""Screen Ravat surface peaks using Moonbroom's Reiner Gamma profile routine.

Run with the reference tracks, Ravat raster and v01 bundle available.
"""
from recovery_paths import ANALYSIS as OUT
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import maximum_filter
from reiner_repeat_pass import GRID, gradient, profile, plot_pass, finish_profiles
from site_gradients import geometry, DATA, SITES

CONTROLS = {"Reiner Gamma": (7.5,-59.), **SITES}


def unit_vector(lat,lon):
    y,x = np.radians([lat,lon])
    return np.array([np.cos(y)*np.cos(x),np.cos(y)*np.sin(x),np.sin(y)])


def targets():
    path = next(DATA.parents[1].glob("Magnetic_model_surface_Ravat_2020/*total*.tif"))
    image = Image.open(path)
    dx,dy,_ = image.tag_v2[33550]
    assert image.tag_v2[33922][3:5] == (-180.,90.)
    field = np.asarray(image)
    peaks = np.argwhere((field>=50) & (field==maximum_filter(field,41,mode=["nearest","wrap"])))
    sites = dict(CONTROLS)
    strengths = {}
    for i,j in sorted(peaks,key=lambda p:-field[tuple(p)]):
        lat,lon = round(float(90-(i+.5)*dy),1),round(float((j+.5)*dx-180),1)
        if any(unit_vector(lat,lon)@unit_vector(*pos)>np.cos(np.radians(6.5)) for pos in sites.values()):
            continue
        name = f"P{len(strengths)+1:03}"
        sites[name] = (lat,lon)
        strengths[name] = float(field[i,j])
    return sites,strengths


def run():
    sites,strengths = targets()
    corrected = next((DATA.parent/"calibration/reference").glob("*19990130*.tab"))
    print(len(strengths),"new targets",flush=True)
    records = []
    for name,day,t,s,utc,delta,alt in geometry(sites,corrected):
        y,x = sites[name]
        r = dict(site=name,lat_deg=y,lon_deg_e=x,model_nT=strengths.get(name),utc=utc,
                 crossing_lon_deg_e=(x+delta+180)%360-180,median_alt_km=alt,accepted=False)
        records.append(r)
        p = profile(day,t,s)
        if p is None:
            continue
        a,b,phase,u,v,spacing,vectors = p
        if not np.isfinite(vectors).all() or np.any(np.diff(a)<=0):
            continue
        g,h = gradient(a,b),gradient(u,v)
        shifts = []
        for offset in range(0,45,9):
            end = offset+(len(a)-offset)//45*45
            dist = a[offset:end].reshape(-1,45).mean(axis=1)
            mag = np.linalg.norm(vectors[offset:end].reshape(-1,45,3).mean(axis=1,dtype=float),axis=1)
            assert dist.min()<=-70 and dist.max()>=70
            shifts.append(gradient(dist,mag).max())
        r.update(accepted=True,bins=len(u),samples=len(a),south_km=u.min(),north_km=u.max(),
                 native_nT_km=g.max(),mean5_nT_km=h.max(),reduction_pct=100*(1-h.max()/g.max()),
                 native_peak_km=GRID[g.argmax()],mean5_peak_km=GRID[h.argmax()],
                 shifted_min_nT_km=min(shifts),shifted_max_nT_km=max(shifts))
    df = pd.DataFrame(records)
    df.to_csv(OUT/"full_profile_crossings.csv",index=False,float_format="%.6f")
    summary = []
    for name,(lat,lon) in sites.items():
        subset = df[df.site==name]
        good = subset[subset.accepted]
        summary.append(dict(site=name,lat_deg=lat,lon_deg_e=lon,model_nT=strengths.get(name),
            eligible=len(subset),accepted=len(good),dates=good.utc.dt.date.nunique(),
            median_native_nT_km=good.native_nT_km.median(),median_mean5_nT_km=good.mean5_nT_km.median(),
            median_reduction_pct=good.reduction_pct.median(),
            lower_all_origins=int((good.native_nT_km>good.shifted_max_nT_km).sum())))
    pd.DataFrame(summary).to_csv(OUT/"full_profile_sites.csv",index=False,float_format="%.4f")




def examples():
    """Compare two pairs with peaks near the same along-track location."""
    from matplotlib.lines import Line2D
    from reiner_repeat_pass import plt
    selected = {("P021","1999-04-21 21:59"):0, ("P021","1999-04-21 23:51"):1,
                ("P065","1999-03-01 02:21"):2, ("P065","1999-07-01 23:46"):3}
    target = {"P021":"Abel", "P065":"Crozier"}
    sites,_ = targets()
    rows = pd.read_csv(OUT/"full_profile_crossings.csv")
    fig,axes = plt.subplots(4,2,figsize=(10,8.2),sharex=True)
    fig.subplots_adjust(left=.112,right=.98,top=.916,bottom=.116,hspace=.46,wspace=.22)
    seen = set()
    for name,day,t,s,utc,delta,alt in geometry({k:sites[k] for k in target}):
        key = name,utc.strftime("%Y-%m-%d %H:%M")
        if key not in selected:
            continue
        i = selected[key]
        seen.add(i)
        x,y,_,u,v,_,_ = profile(day,t,s)
        g,h = gradient(x,y),gradient(u,v)
        check = rows[(rows.site==name)&rows.utc.str.startswith(key[1])&rows.accepted].iloc[0]
        np.testing.assert_allclose([g.max(),h.max()],[check.native_nT_km,check.mean5_nT_km],atol=1e-6)
        plot_pass(axes[i],utc,sites[name][1]+delta,alt,x,y,u,v,g,h)
    assert len(seen)==4
    fig.suptitle("Full profiles at Abel and Crozier",fontweight="bold",y=.982)
    # Leave space for the third row's titles below the divider.
    gap = axes[1,0].get_position().y0 - axes[2,0].get_position().y1
    divider = axes[1,0].get_position().y0 - .34*gap
    fig.add_artist(Line2D([.007,.98],[divider,divider],transform=fig.transFigure,
                          color="black",linewidth=1.1))
    for start, label in ((0, target["P021"]), (2, target["P065"])):
        center = (axes[start,0].get_position().y1 + axes[start+1,0].get_position().y0)/2
        fig.text(.021, center, label, rotation=90, ha="center", va="center",
                 fontsize=14, fontweight="bold")
    finish_profiles(fig,axes)
    fig.savefig(OUT/"full_profile_examples.pdf")
    fig.savefig(OUT.parent/"figures/abel_crozier.pdf")
    plt.close(fig)


def spa_figure():
    """Show every accepted crossing at the interior SPA reference site."""
    from reiner_repeat_pass import plt
    df = pd.read_csv(OUT/"full_profile_crossings.csv",parse_dates=["utc"])
    spa = df[(df.site=="SPA") & df.accepted].sort_values("utc")
    fig,ax = plt.subplots(figsize=(7,3.55))
    fig.subplots_adjust(left=.18,right=.78,top=.86,bottom=.15)
    y = np.arange(len(spa))
    ax.hlines(y,spa.mean5_nT_km,spa.native_nT_km,color=".65",lw=1.6)
    ax.scatter(spa.native_nT_km,y,s=25,color="#1b638e",label="9 Hz",zorder=3)
    ax.scatter(spa.mean5_nT_km,y,s=24,color="#be5429",marker="s",label="5 s vector mean",zorder=3)
    ax.set_yticks(y,spa.utc.dt.strftime("%d %b   %H:%M"))
    ax.set_ylim(len(spa)-.5,-.5)
    ax.set_xlim(0,.60)
    ax.set_xlabel("Maximum absolute gradient (nT/km)")
    ax.grid(axis="x",color=".9")
    ax.tick_params(axis="y",length=0,pad=8)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.005),frameon=False,ncol=2)
    ax.text(-.025,1.055,"1999 (UTC)",ha="right",transform=ax.transAxes,weight="bold")
    for x,label,col,fmt in [(1.09,"Altitude","median_alt_km","{:.1f} km"),
                            (1.27,"Reduction","reduction_pct","{:.1f}%")]:
        ax.text(x,1.055,label,ha="center",transform=ax.transAxes,weight="bold")
        for i,val in enumerate(spa[col]):
            ax.text(x,i,fmt.format(val),ha="center",va="center",transform=ax.get_yaxis_transform())
    fig.savefig(OUT.parent/"figures/spa_gradients.pdf")
    plt.close(fig)


if __name__=="__main__":
    run()
    examples()
    spa_figure()
