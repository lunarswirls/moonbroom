"""Reproduce the LP recovery manuscript's Reiner Gamma maps from the fitted dipoles.

Run with GravMagSphere's virtual environment. Set GRAVMAGSPHERE_ROOT to override
the sibling checkout. Pass --output-dir for an alternate figure directory.
"""
import argparse
from recovery_paths import FIGURES
import os
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np

CODE = Path(os.environ["LP_CODE_ROOT"]) if "LP_CODE_ROOT" in os.environ else Path(__file__).resolve().parents[3]
GMS = Path(os.environ.get("GRAVMAGSPHERE_ROOT", CODE / "GravMagSphere"))
sys.path[:0] = [str(GMS/"src"),str(GMS/"examples/lp9hz_gradient")]
import replot_maps_combined as rg


def compute(run_dir):
    """Apply a 3 km Gaussian to each component before computing the magnitude."""
    rg.SMOOTH_SIGMA_KM = 3.0
    rg.SMOOTH_TOTAL_FROM_COMPONENTS = True
    rg.SMOOTH_MODE = "nearest"
    lon, lat, fields = rg.load_maps(run_dir)
    for row in rg.ROWS:
        total = fields[row]["total"]
        for name,west,east,south,north in [("full",296,308,1,14),("main",300,303.5,6,9),("NE",303.5,306,9.5,12)]:
            region = ((lon>=west)&(lon<=east))[None,:] & ((lat>=south)&(lat<=north))[:,None]
            i,j = np.unravel_index(np.where(region,total,-np.inf).argmax(),total.shape)
            print(row,name,total[i,j],lon[j],lat[i])
    return lon,lat,fields


def plot(lon,lat,fields,out):
    out.mkdir(exist_ok=True,parents=True)
    limits=rg.color_limits(fields)
    print(limits)
    mpl.rcParams.update({'font.size':19,'axes.labelsize':22,'axes.titlesize':26,'pdf.fonttype':42,
                         'xtick.major.size':5,'ytick.major.size':5,'axes.linewidth':1.1})
    fig=plt.figure(figsize=(17,8.06))
    # Inches at the native figure size. Allocate the same map area to all panels.
    width=2.73
    height=width*np.ptp(lat)/np.ptp(lon)
    def axes(x,y,w,h):
        return fig.add_axes([x/17,y/8.06,w/17,h/8.06])
    for r,(row, label) in enumerate(zip(rg.ROWS,rg.ROW_LABELS)):
        y=4.34 if r==0 else .99
        fig.text(.26/17,(y+height/2)/8.06,label,rotation=90,ha="center",va="center",weight="bold",fontsize=25)
        for j,key in enumerate(rg.COMPONENTS):
            x=1.44+3.91*j
            ax=axes(x,y,width,height)
            mag=key=="total"
            v=limits[row][key]
            mesh=ax.pcolormesh(lon,lat,fields[row][key],shading='auto',cmap=rg.TOTAL_CMAP if mag else rg.CMAP,
                              vmin=0 if mag else -v,vmax=v,rasterized=True)
            ax.set(xlim=(lon.min(),lon.max()),ylim=(lat.min(),lat.max()),aspect="equal")
            ax.set_xticks([298,302,306])
            ax.set_yticks([2,5,8,11,14])
            ax.tick_params(labelleft=j==0,labelbottom=r==1,pad=5)
            if r==0:
                ax.set_title(rg.LABELS[key]+" (nT)",pad=12)
            scale=axes(x+width+.085,y,.135,height)
            step=([10,5,5,10],[75,50,50,50])[r][j]
            end=int(v/step)*step
            ticks=np.arange(0 if mag else -end,end+step,step)
            cbar=fig.colorbar(mesh,cax=scale,extend='max' if mag else 'both',ticks=FixedLocator(ticks))
            cbar.ax.tick_params(labelsize=18,pad=3,length=3)
    fig.supylabel("Latitude (°N)",x=.035,y=.535,va='center',fontsize=22)
    fig.supxlabel("Longitude (°E)",y=.018,fontsize=22)
    fig.savefig(out/"reiner_gamma_maps.pdf",dpi=300)
    fig.savefig(out/"reiner_gamma_maps.png",dpi=240)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=FIGURES)
    args=parser.parse_args()
    plot(*compute(rg.RUN_DIR),args.output_dir)
