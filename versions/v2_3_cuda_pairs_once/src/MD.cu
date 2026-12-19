/*
 MD.c - a simple molecular dynamics program for simulating real gas properties of Lennard-Jones particles.
 
 Copyright (C) 2016  Jonathan J. Foley IV, Chelsea Sweet, Oyewumi Akinfenwa
 
 This program is free software: you can redistribute it and/or modify
 it under the terms of the GNU General Public License as published by
 the Free Software Foundation, either version 3 of the License, or
 (at your option) any later version.
 
 This program is distributed in the hope that it will be useful,
 but WITHOUT ANY WARRANTY; without even the implied warranty of
 MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 GNU General Public License for more details.
 
 You should have received a copy of the GNU General Public License
 along with this program.  If not, see <http://www.gnu.org/licenses/>.
 
 Electronic Contact:  foleyj10@wpunj.edu
 Mail Contact:   Prof. Jonathan Foley
 Department of Chemistry, William Paterson University
 300 Pompton Road
 Wayne NJ 07470
 
 */
#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<string.h>
#include<chrono>
#include<cuda_runtime.h>


// Number of particles. To simulate another size, compile with -DN_ATOMS=...
#ifndef N_ATOMS
#define N_ATOMS 5000
#endif
int N;

//  Lennard-Jones parameters in natural units!
double sigma = 1.;
double epsilon = 1.;
double m = 1.;
double kB = 1.;

double NA = 6.022140857e23;
double kBSI = 1.38064852e-23;  // m^2*kg/(s^2*K)

//  Size of box, which will be specified in natural units
double L;

//  Initial Temperature in Natural Units
double Tinit;  //2;
//  Vectors!
//
const int MAXPART=N_ATOMS+1;
//  Position
double r[MAXPART][3];
//  Velocity
double v[MAXPART][3];
//  Acceleration
double a[MAXPART][3];
//  Force
double F[MAXPART][3];
//  Potential energy of the system, computed together with the accelerations
double potentialEnergy;
//  Sum of the squared velocities of all atoms, computed on the GPU at the end of each step
double sumV2;

// atom type
char atype[10];
//  Function prototypes
//  initialize positions on simple cubic lattice, also calls function to initialize velocities
void initialize();  
//  update positions and velocities using Velocity Verlet algorithm 
//  print particle coordinates to file for rendering via VMD or other animation software
//  return 'instantaneous pressure'
double VelocityVerlet(double dt, int iter, FILE *fp);  
//  Compute Force using F = -dV/dr
//  solve F = ma for use in Velocity Verlet
void computeAccelerations();
//  Start the GPU and copy the atoms to it; release the GPU at the end
void startGPU();
void closeGPU();
//  Milliseconds since the first call, for the times reported at the end
double now_ms();
#ifndef PRINT_TIMES
#define PRINT_TIMES 0   // 1: print the time of each part of the program at the end (to stderr)
#endif
//  Numerical Recipes function for generation gaussian distribution
double gaussdist();
//  Initialize velocities according to user-supplied initial Temperature (Tinit)
void initializeVelocities();
//  Compute total potential energy from particle coordinates
double Potential();
//  Compute mean squared velocity from particle velocities
double MeanSquaredVelocity();
//  Compute total kinetic energy from particle mass and velocities
double Kinetic();

int main()
{
    now_ms();   // the clock starts here
    
    //  variable delcarations
    int i;
    double dt, Vol, Temp, Press, Pavg, Tavg, rho;
    double VolFac, TempFac, PressFac, timefac;
    double KE, PE, mvs, gc, Z;
    char prefix[1000], tfn[1000], ofn[1000], afn[1000];
    FILE *tfp, *ofp, *afp;
    
    
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("                  WELCOME TO WILLY P CHEM MD!\n");
    printf("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("\n  ENTER A TITLE FOR YOUR CALCULATION!\n");
    scanf("%s",prefix);
    strcpy(tfn,prefix);
    strcat(tfn,"_traj.xyz");
    strcpy(ofn,prefix);
    strcat(ofn,"_output.txt");
    strcpy(afn,prefix);
    strcat(afn,"_average.txt");
    
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("                  TITLE ENTERED AS '%s'\n",prefix);
    printf("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    
    /*     Table of values for Argon relating natural units to SI units:
     *     These are derived from Lennard-Jones parameters from the article
     *     "Liquid argon: Monte carlo and molecular dynamics calculations"
     *     J.A. Barker , R.A. Fisher & R.O. Watts
     *     Mol. Phys., Vol. 21, 657-673 (1971)
     *
     *     mass:     6.633e-26 kg          = one natural unit of mass for argon, by definition
     *     energy:   1.96183e-21 J      = one natural unit of energy for argon, directly from L-J parameters
     *     length:   3.3605e-10  m         = one natural unit of length for argon, directly from L-J parameters
     *     volume:   3.79499-29 m^3        = one natural unit of volume for argon, by length^3
     *     time:     1.951e-12 s           = one natural unit of time for argon, by length*sqrt(mass/energy)
     ***************************************************************************************/
    
    //  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    //  Edit these factors to be computed in terms of basic properties in natural units of
    //  the gas being simulated
    
    
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("  WHICH NOBLE GAS WOULD YOU LIKE TO SIMULATE? (DEFAULT IS ARGON)\n");
    printf("\n  FOR HELIUM,  TYPE 'He' THEN PRESS 'return' TO CONTINUE\n");
    printf("  FOR NEON,    TYPE 'Ne' THEN PRESS 'return' TO CONTINUE\n");
    printf("  FOR ARGON,   TYPE 'Ar' THEN PRESS 'return' TO CONTINUE\n");
    printf("  FOR KRYPTON, TYPE 'Kr' THEN PRESS 'return' TO CONTINUE\n");
    printf("  FOR XENON,   TYPE 'Xe' THEN PRESS 'return' TO CONTINUE\n");
    printf("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    scanf("%s",atype);
    
    if (strcmp(atype,"He")==0) {
        
        VolFac = 1.8399744000000005e-29;
        PressFac = 8152287.336171632;
        TempFac = 10.864459551225972;
        timefac = 1.7572698825166272e-12;
        
    }
    else if (strcmp(atype,"Ne")==0) {
        
        VolFac = 2.0570823999999997e-29;
        PressFac = 27223022.27659913;
        TempFac = 40.560648991243625;
        timefac = 2.1192341945685407e-12;
        
    }
    else if (strcmp(atype,"Ar")==0) {
        
        VolFac = 3.7949992920124995e-29;
        PressFac = 51695201.06691862;
        TempFac = 142.0950000000000;
        timefac = 2.09618e-12;
        //strcpy(atype,"Ar");
        
    }
    else if (strcmp(atype,"Kr")==0) {
        
        VolFac = 4.5882712000000004e-29;
        PressFac = 59935428.40275003;
        TempFac = 199.1817584391428;
        timefac = 8.051563913585078e-13;
        
    }
    else if (strcmp(atype,"Xe")==0) {
        
        VolFac = 5.4872e-29;
        PressFac = 70527773.72794868;
        TempFac = 280.30305642163006;
        timefac = 9.018957925790732e-13;
        
    }
    else {
        
        VolFac = 3.7949992920124995e-29;
        PressFac = 51695201.06691862;
        TempFac = 142.0950000000000;
        timefac = 2.09618e-12;
        strcpy(atype,"Ar");
        
    }
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("\n                     YOU ARE SIMULATING %s GAS! \n",atype);
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    
    printf("\n  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("\n  YOU WILL NOW ENTER A FEW SIMULATION PARAMETERS\n");
    printf("  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n");
    printf("\n\n  ENTER THE INTIAL TEMPERATURE OF YOUR GAS IN KELVIN\n");
    scanf("%lf",&Tinit);
    // Make sure temperature is a positive number!
    if (Tinit<0.) {
        printf("\n  !!!!! ABSOLUTE TEMPERATURE MUST BE A POSITIVE NUMBER!  PLEASE TRY AGAIN WITH A POSITIVE TEMPERATURE!!!\n");
        exit(0);
    }
    // Convert initial temperature from kelvin to natural units
    Tinit /= TempFac;
    
    
    printf("\n\n  ENTER THE NUMBER DENSITY IN moles/m^3\n");
    printf("  FOR REFERENCE, NUMBER DENSITY OF AN IDEAL GAS AT STP IS ABOUT 40 moles/m^3\n");
    printf("  NUMBER DENSITY OF LIQUID ARGON AT 1 ATM AND 87 K IS ABOUT 35000 moles/m^3\n");
    
    scanf("%lf",&rho);
    
    N = N_ATOMS;
    Vol = N/(rho*NA);
    
    Vol /= VolFac;
    
    //  Limiting N to MAXPART for practical reasons
    if (N>=MAXPART) {
        
        printf("\n\n\n  MAXIMUM NUMBER OF PARTICLES IS %i\n\n  PLEASE ADJUST YOUR INPUT FILE ACCORDINGLY \n\n", MAXPART);
        exit(0);
        
    }
    //  Check to see if the volume makes sense - is it too small?
    //  Remember VDW radius of the particles is 1 natural unit of length
    //  and volume = L*L*L, so if V = N*L*L*L = N, then all the particles
    //  will be initialized with an interparticle separation equal to 2xVDW radius
    if (Vol<N) {
        
        printf("\n\n\n  YOUR DENSITY IS VERY HIGH!\n\n");
        printf("  THE NUMBER OF PARTICLES IS %i AND THE AVAILABLE VOLUME IS %f NATURAL UNITS\n",N,Vol);
        printf("  SIMULATIONS WITH DENSITY GREATER THAN 1 PARTCICLE/(1 Natural Unit of Volume) MAY DIVERGE\n");
        printf("  PLEASE ADJUST YOUR INPUT FILE ACCORDINGLY AND RETRY\n\n");
        exit(0);
    }
    // Vol = L*L*L;
    // Length of the box in natural units:
    L = pow(Vol,(1./3));
    
    //  Files that we can write different quantities to
    tfp = fopen(tfn,"w");     //  The MD trajectory, coordinates of every particle at each timestep
    ofp = fopen(ofn,"w");     //  Output of other quantities (T, P, gc, etc) at every timestep
    afp = fopen(afn,"w");    //  Average T, P, gc, etc from the simulation
    
    int NumTime;
    if (strcmp(atype,"He")==0) {
        
        // dt in natural units of time s.t. in SI it is 5 f.s. for all other gasses
        dt = 0.2e-14/timefac;
        //  We will run the simulation for NumTime timesteps.
        //  The total time will be NumTime*dt in natural units
        //  And NumTime*dt multiplied by the appropriate conversion factor for time in seconds
        NumTime=50000;
    }
    else {
        dt = 0.5e-14/timefac;
        NumTime=200;
        
    }
    
    //  Put all the atoms in simple crystal lattice and give them random velocities
    //  that corresponds to the initial temperature we have specified
    initialize();
    
    //  Based on their positions, calculate the ininial intermolecular forces
    //  The accellerations of each particle will be defined from the forces and their
    //  mass, and this will allow us to update their positions via Newton's law
    double tSetup = now_ms();
    startGPU();
    double tStartup = now_ms();
    computeAccelerations();
    double tFirst = now_ms();
    
    
    // Print number of particles to the trajectory file
    fprintf(tfp,"%i\n",N);
    
    //  We want to calculate the average Temperature and Pressure for the simulation
    //  The variables need to be set to zero initially
    Pavg = 0;
    Tavg = 0;
    
    
    int tenp = floor(NumTime/10);
    fprintf(ofp,"  time (s)              T(t) (K)              P(t) (Pa)           Kinetic En. (n.u.)     Potential En. (n.u.) Total En. (n.u.)\n");
    printf("  PERCENTAGE OF CALCULATION COMPLETE:\n  [");
    for (i=0; i<NumTime+1; i++) {
        
        //  This just prints updates on progress of the calculation for the users convenience
        if (i==tenp) printf(" 10 |");
        else if (i==2*tenp) printf(" 20 |");
        else if (i==3*tenp) printf(" 30 |");
        else if (i==4*tenp) printf(" 40 |");
        else if (i==5*tenp) printf(" 50 |");
        else if (i==6*tenp) printf(" 60 |");
        else if (i==7*tenp) printf(" 70 |");
        else if (i==8*tenp) printf(" 80 |");
        else if (i==9*tenp) printf(" 90 |");
        else if (i==10*tenp) printf(" 100 ]\n");
        fflush(stdout);
        
        
        // This updates the positions and velocities using Newton's Laws
        // Also computes the Pressure as the sum of momentum changes from wall collisions / timestep
        // which is a Kinetic Theory of gasses concept of Pressure
        Press = VelocityVerlet(dt, i+1, tfp);
        Press *= PressFac;
        
        //  !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
        //  Now we would like to calculate somethings about the system:
        //  Instantaneous mean velocity squared, Temperature, Pressure
        //  Potential, and Kinetic Energy
        //  We would also like to use the IGL to try to see if we can extract the gas constant
        mvs = MeanSquaredVelocity();
        KE = Kinetic();
        PE = Potential();
        
        // Temperature from Kinetic Theory
        Temp = m*mvs/(3*kB) * TempFac;
        
        // Instantaneous gas constant and compressibility - not well defined because
        // pressure may be zero in some instances because there will be zero wall collisions,
        // pressure may be very high in some instances because there will be a number of collisions
        gc = NA*Press*(Vol*VolFac)/(N*Temp);
        Z  = Press*(Vol*VolFac)/(N*kBSI*Temp);
        
        Tavg += Temp;
        Pavg += Press;
        
        fprintf(ofp,"  %8.4e  %20.8f  %20.8f %20.8f  %20.8f  %20.8f \n",i*dt*timefac,Temp,Press,KE, PE, KE+PE);
        
        
    }
    
    double tSteps = now_ms();
    closeGPU();
    double tClose = now_ms();

    // Because we have calculated the instantaneous temperature and pressure,
    // we can take the average over the whole simulation here
    Pavg /= NumTime;
    Tavg /= NumTime;
    Z = Pavg*(Vol*VolFac)/(N*kBSI*Tavg);
    gc = NA*Pavg*(Vol*VolFac)/(N*Tavg);
    fprintf(afp,"  Total Time (s)      T (K)               P (Pa)      PV/nT (J/(mol K))         Z           V (m^3)              N\n");
    fprintf(afp," --------------   -----------        ---------------   --------------   ---------------   ------------   -----------\n");
    fprintf(afp,"  %8.4e  %15.5f       %15.5f     %10.5f       %10.5f        %10.5e         %i\n",i*dt*timefac,Tavg,Pavg,gc,Z,Vol*VolFac,N);
    
    printf("\n  TO ANIMATE YOUR SIMULATION, OPEN THE FILE \n  '%s' WITH VMD AFTER THE SIMULATION COMPLETES\n",tfn);
    printf("\n  TO ANALYZE INSTANTANEOUS DATA ABOUT YOUR MOLECULE, OPEN THE FILE \n  '%s' WITH YOUR FAVORITE TEXT EDITOR OR IMPORT THE DATA INTO EXCEL\n",ofn);
    printf("\n  THE FOLLOWING THERMODYNAMIC AVERAGES WILL BE COMPUTED AND WRITTEN TO THE FILE  \n  '%s':\n",afn);
    printf("\n  AVERAGE TEMPERATURE (K):                 %15.5f\n",Tavg);
    printf("\n  AVERAGE PRESSURE  (Pa):                  %15.5f\n",Pavg);
    printf("\n  PV/nT (J * mol^-1 K^-1):                 %15.5f\n",gc);
    printf("\n  PERCENT ERROR of pV/nT AND GAS CONSTANT: %15.5f\n",100*fabs(gc-8.3144598)/8.3144598);
    printf("\n  THE COMPRESSIBILITY (unitless):          %15.5f \n",Z);
    printf("\n  TOTAL VOLUME (m^3):                      %10.5e \n",Vol*VolFac);
    printf("\n  NUMBER OF PARTICLES (unitless):          %i \n", N);
    
    
    
    
    fclose(tfp);
    fclose(ofp);
    fclose(afp);
    
    // Times of each part, for the benchmark scripts (compile with -DPRINT_TIMES=1). To stderr, so
    // the program's normal output does not change.
    if (PRINT_TIMES)
        fprintf(stderr, "setup_ms=%.3f startup_ms=%.3f first_ms=%.3f steps_ms=%.3f close_ms=%.3f main_ms=%.3f\n",
                tSetup, tStartup - tSetup, tFirst - tStartup, tSteps - tFirst, tClose - tSteps, now_ms());
    
    return 0;
}


double now_ms() {
    static const auto start = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}


void initialize() {
    int n, p, i, j, k;
    double pos;
    
    // Number of atoms in each direction
    n = int(ceil(pow(N, 1.0/3)));
    
    //  spacing between atoms along a given direction
    pos = L / n;
    
    //  index for number of particles assigned positions
    p = 0;
    //  initialize positions
    for (i=0; i<n; i++) {
        for (j=0; j<n; j++) {
            for (k=0; k<n; k++) {
                if (p<N) {
                    
                    r[p][0] = (i + 0.5)*pos;
                    r[p][1] = (j + 0.5)*pos;
                    r[p][2] = (k + 0.5)*pos;
                }
                p++;
            }
        }
    }
    
    // Call function to initialize velocities
    initializeVelocities();
    
    /***********************************************
     *   Uncomment if you want to see what the initial positions and velocities are
     printf("  Printing initial positions!\n");
     for (i=0; i<N; i++) {
     printf("  %6.3e  %6.3e  %6.3e\n",r[i][0],r[i][1],r[i][2]);
     }
     
     printf("  Printing initial velocities!\n");
     for (i=0; i<N; i++) {
     printf("  %6.3e  %6.3e  %6.3e\n",v[i][0],v[i][1],v[i][2]);
     }
     */
    
    
    
}   


//  Function to calculate the averaged velocity squared
double MeanSquaredVelocity() {
    return sumV2 / N;
}

//  Function to calculate the kinetic energy of the system
double Kinetic() {
    return m * sumV2 / 2.;
}


// Function to return the potential energy of the system.
// It was computed on the GPU together with the forces, and added up at the end of the step.
double Potential() {
    return potentialEnergy;
}



//   GPU version, with the whole time step on the GPU. Positions, velocities and accelerations
//   are copied there once, at the start, and stay in GPU memory. Each step runs 3 kernels:
//     moveAtoms     new positions and first half of the velocity update
//     computeForces accelerations and potential energy at the new positions
//     finishStep    second half of the velocity update, walls, and sums for the output
//   Each kernel starts only after the previous one has finished. moveAtoms and finishStep use
//   one GPU thread per atom. Unlike V2.2, computeForces computes each pair only once and uses
//   the result for both atoms (Newton's 3rd law), as the CPU version V1.5 does.

const int THREADS_PER_BLOCK = 128;   // moveAtoms and finishStep
const int SUMS = 3;   // values summed over the atoms: potential energy, v^2, wall impulse

//   Shape of computeForces; can be changed with -DFORCE_BLOCK=... -DSHARES=... -DSHARED_SUMS=...
const int GROUP = 32;           // atoms per group = threads per warp (fixed by the GPU)
#ifndef FORCE_BLOCK
#define FORCE_BLOCK 128         // threads per block
#endif
#ifndef SHARES
#define SHARES 32               // warps that share the work of each group of atoms
#endif
#ifndef SHARED_SUMS
#define SHARED_SUMS 1           // 1: add up in shared memory first; 0: one atomic add per pair
#endif
const int WARPS_PER_BLOCK = FORCE_BLOCK / GROUP;
static_assert(FORCE_BLOCK % GROUP == 0, "a block must hold whole warps");

__global__ void moveAtoms(double *pos, double *vel, const double *acc, int n, double dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;   // the last block can have more threads than atoms left

    for (int k = 0; k < 3; k++) {
        pos[3*i+k] += vel[3*i+k]*dt + 0.5*acc[3*i+k]*dt*dt;
        vel[3*i+k] += 0.5*acc[3*i+k]*dt;
    }
}

//   Uses the derivative of the Lennard-Jones potential to calculate the force on each atom.
//   Then uses a = F/m (m = 1). The atoms are split into groups of 32. Group I meets itself and
//   the groups at distance d = 1, 2, ... up to half of the groups (after the last group comes
//   the first again), so every two groups meet once and all groups have about the same work.
//   SHARES warps divide the distances of group I among them.
//
//   When two groups meet, thread t of the warp has atom t of group I and takes the 32 atoms of
//   group J one at a time, starting at atom t. So in each round the 32 threads are at 32
//   different atoms of J, and can add to their sums in shared memory without a data race; the
//   __syncwarp() makes all of them finish a round before the next one starts.
//   Other warps also have results for the same atoms, so adding to acc and pot must be atomic.
__global__ void computeForces(const double *pos, double *acc, double *pot, int n) {
    __shared__ double other[3][FORCE_BLOCK];   // forces on the atoms of J, one place per atom
    int t = threadIdx.x % GROUP;
    int mine = threadIdx.x, first = mine - t;  // own place in other[], and first place of the warp
    int warp = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / GROUP;
    int groups = (n + GROUP - 1) / GROUP;
    int I = warp / SHARES;
    if (I >= groups) return;   // the last block can have more warps than work left

    int i = GROUP*I + t;       // the last group can have fewer than 32 atoms: i < n is checked
    double xi = 0, yi = 0, zi = 0;
    if (i < n) { xi = pos[3*i];  yi = pos[3*i+1];  zi = pos[3*i+2]; }
    double ax = 0, ay = 0, az = 0, p = 0;

    for (int d = warp % SHARES; d <= groups/2; d += SHARES) {
        // With an even number of groups, I and J see each other at the largest distance
        if (2*d == groups && I >= d) continue;
        int J = (I + d) % groups;

        other[0][mine] = other[1][mine] = other[2][mine] = 0;
        __syncwarp();

        // Inside one group (d = 0) each pair is computed twice and no atom meets itself
        for (int round = (d == 0 ? 1 : 0); round < GROUP; round++) {
            int u = (t + round) % GROUP;
            int j = GROUP*J + u;
            if (i < n && j < n) {
                double dx = xi - pos[3*j];
                double dy = yi - pos[3*j+1];
                double dz = zi - pos[3*j+2];
                double rSqd = dx*dx + dy*dy + dz*dz;

                //  Same arithmetic as V1.5
                double invRSqd = 1.0 / rSqd;                    // 1 / r^2
                double invR6   = invRSqd * invRSqd * invRSqd;   // 1 / r^6
                double invR12  = invR6 * invR6;                 // 1 / r^12
                double forceFactor = 24 * (2 * invR12 - invR6) * invRSqd;
                double fx = dx * forceFactor, fy = dy * forceFactor, fz = dz * forceFactor;

                ax += fx;  ay += fy;  az += fz;
                if (d > 0) {   // equal and opposite force on atom j
#if SHARED_SUMS
                    other[0][first+u] -= fx;  other[1][first+u] -= fy;  other[2][first+u] -= fz;
#else
                    atomicAdd(&acc[3*j], -fx);  atomicAdd(&acc[3*j+1], -fy);  atomicAdd(&acc[3*j+2], -fz);
#endif
                }
                // The output counts the energy of each pair twice, as the original code does
                p += (d > 0 ? 8 : 4) * (invR12 - invR6);
            }
            __syncwarp();
        }

        int j = GROUP*J + t;
        if (SHARED_SUMS && d > 0 && j < n)
            for (int k = 0; k < 3; k++) atomicAdd(&acc[3*j+k], other[k][mine]);
    }

    if (i < n) {
        atomicAdd(&acc[3*i], ax);  atomicAdd(&acc[3*i+1], ay);  atomicAdd(&acc[3*i+2], az);
        atomicAdd(&pot[i], p);
    }
}

//   The sums over the atoms are done in two levels: each block adds up its own atoms and
//   writes one partial sum to its own place in sums[]; the CPU adds the few partial sums.
__global__ void finishStep(const double *pos, double *vel, const double *acc, const double *pot,
                           double *sums, int n, double dt, double boxL) {
    __shared__ double part[SUMS][THREADS_PER_BLOCK];   // one place per thread of the block
    int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    double v2 = 0, impulse = 0, p = 0;                 // stay 0 in threads without an atom

    if (i < n) {
        p = pot[i];
        for (int k = 0; k < 3; k++) {
            double x = pos[3*i+k];
            double vk = vel[3*i+k] + 0.5*acc[3*i+k]*dt;
            if (x < 0.)    { vk = -vk; impulse += 2*fabs(vk)/dt; }   // elastic "left" walls
            if (x >= boxL) { vk = -vk; impulse += 2*fabs(vk)/dt; }   // elastic "right" walls
            vel[3*i+k] = vk;
            v2 += vk*vk;
        }
    }
    part[0][t] = p;  part[1][t] = v2;  part[2][t] = impulse;

    __syncthreads();   // all the values of the block are written before they are added
    if (t < SUMS) {    // thread 0 adds the energies, thread 1 the v^2, thread 2 the impulses
        double s = 0;
        for (int u = 0; u < THREADS_PER_BLOCK; u++) s += part[t][u];
        sums[SUMS*blockIdx.x + t] = s;
    }
}

// Stops the program with a message if a CUDA call fails.
static void check(cudaError_t err, const char *what) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error in %s: %s\n", what, cudaGetErrorString(err));
        exit(1);
    }
}

// Arrays in GPU memory
static double *dPos, *dVel, *dAcc, *dPot, *dSums;
static int blocks, forceBlocks;

//   Called once, after initialize(). The first CUDA call also starts up the GPU.
void startGPU() {
    int warps = (N + GROUP - 1) / GROUP * SHARES;
    forceBlocks = (warps + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
    blocks = (N + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    check(cudaMalloc(&dPos, 3 * N * sizeof(double)), "malloc pos");
    check(cudaMalloc(&dVel, 3 * N * sizeof(double)), "malloc vel");
    check(cudaMalloc(&dAcc, 3 * N * sizeof(double)), "malloc acc");
    check(cudaMalloc(&dPot, N * sizeof(double)), "malloc pot");
    check(cudaMalloc(&dSums, SUMS * blocks * sizeof(double)), "malloc sums");

    check(cudaMemcpy(dPos, r, 3 * N * sizeof(double), cudaMemcpyHostToDevice), "copy pos");
    check(cudaMemcpy(dVel, v, 3 * N * sizeof(double), cudaMemcpyHostToDevice), "copy vel");
}

//   The warps add their results to acc and pot, so both start each step at zero
static void launchForces() {
    check(cudaMemset(dAcc, 0, 3 * N * sizeof(double)), "clear acc");
    check(cudaMemset(dPot, 0, N * sizeof(double)), "clear pot");
    computeForces<<<forceBlocks, FORCE_BLOCK>>>(dPos, dAcc, dPot, N);
}

//   The first forces, before the time steps
void computeAccelerations() {
    launchForces();
    check(cudaGetLastError(), "computeForces");
    check(cudaDeviceSynchronize(), "first forces");   // so that its time is measured apart
}

//   Frees the GPU memory and ends the program's connection to the GPU
void closeGPU() {
    check(cudaFree(dPos), "free pos");
    check(cudaFree(dVel), "free vel");
    check(cudaFree(dAcc), "free acc");
    check(cudaFree(dPot), "free pot");
    check(cudaFree(dSums), "free sums");
    check(cudaDeviceReset(), "close");
}

// returns sum of dv/dt*m/A (aka Pressure) from elastic collisions with walls
double VelocityVerlet(double dt, int iter, FILE *fp) {
    static double sums[SUMS * (MAXPART / THREADS_PER_BLOCK + 1)];

    moveAtoms<<<blocks, THREADS_PER_BLOCK>>>(dPos, dVel, dAcc, N, dt);
    launchForces();
    finishStep<<<blocks, THREADS_PER_BLOCK>>>(dPos, dVel, dAcc, dPot, dSums, N, dt, L);
    check(cudaGetLastError(), "time step");

    // The only copy of the step: 3 values per block. It waits for the kernels to finish.
    check(cudaMemcpy(sums, dSums, SUMS * blocks * sizeof(double), cudaMemcpyDeviceToHost), "copy sums");

    double pe = 0., v2 = 0., psum = 0.;
    for (int b = 0; b < blocks; b++) {
        pe   += sums[SUMS*b];
        v2   += sums[SUMS*b + 1];
        psum += sums[SUMS*b + 2];
    }
    potentialEnergy = pe;   // the kernel counted the energy of every pair twice, as the original code
    sumV2 = v2;

    return psum/(6*L*L);
}


void initializeVelocities() {
    
    int i, j;
    
    for (i=0; i<N; i++) {
        
        for (j=0; j<3; j++) {
            //  Pull a number from a Gaussian Distribution
            v[i][j] = gaussdist();
            
        }
    }
    
    // Vcm = sum_i^N  m*v_i/  sum_i^N  M
    // Compute center-of-mas velocity according to the formula above
    double vCM[3] = {0, 0, 0};
    
    for (i=0; i<N; i++) {
        for (j=0; j<3; j++) {
            
            vCM[j] += m*v[i][j];
            
        }
    }
    
    
    for (i=0; i<3; i++) vCM[i] /= N*m;
    
    //  Subtract out the center-of-mass velocity from the
    //  velocity of each particle... effectively set the
    //  center of mass velocity to zero so that the system does
    //  not drift in space!
    for (i=0; i<N; i++) {
        for (j=0; j<3; j++) {
            
            v[i][j] -= vCM[j];
            
        }
    }
    
    //  Now we want to scale the average velocity of the system
    //  by a factor which is consistent with our initial temperature, Tinit
    double vSqdSum, lambda;
    vSqdSum=0.;
    for (i=0; i<N; i++) {
        for (j=0; j<3; j++) {
            
            vSqdSum += v[i][j]*v[i][j];
            
        }
    }
    
    lambda = sqrt( 3*(N-1)*Tinit/vSqdSum);
    
    for (i=0; i<N; i++) {
        for (j=0; j<3; j++) {
            
            v[i][j] *= lambda;
            
        }
    }
}


//  Numerical recipes Gaussian distribution number generator
double gaussdist() {
    static bool available = false;
    static double gset;
    double fac, rsq, v1, v2;
    if (!available) {
        do {
            v1 = 2.0 * rand() / double(RAND_MAX) - 1.0;
            v2 = 2.0 * rand() / double(RAND_MAX) - 1.0;
            rsq = v1 * v1 + v2 * v2;
        } while (rsq >= 1.0 || rsq == 0.0);
        
        fac = sqrt(-2.0 * log(rsq) / rsq);
        gset = v1 * fac;
        available = true;
        
        return v2*fac;
    } else {
        
        available = false;
        return gset;
        
    }
}