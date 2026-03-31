from numpy import *


def slr_curve1(time_l, t_c_l, slr_amplitude_l, sd_l):
    time_n_l = len(time_l)
    slr_l = zeros(time_n_l)
    for i in range(time_n_l):
        if time_l[i] <= t_c_l:
            slr_l[i] = slr_amplitude_l * exp(
                -1.0 * (time_l[i] - t_c_l) ** 2.0 / (2.0 * sd_l**2.0)
            )
        else:
            slr_l[i] = slr_amplitude_l
    return slr_l


def find_event_index(time_l, event_l):
    # print(event_l)
    indices_a = zeros(len(event_l))
    for i_e_l in range(len(event_l)):
        dummy = where(event_l[i_e_l] >= time_l)
        index_a = dummy[0][-1]
        #    println(event_l[i_e_l], " --> ", index_d[end])
        indices_a[i_e_l] = time_l[index_a]
    return indices_a


def check_event_ws1(time_l, event_time_l, marsh_ll, des):
    tsunami_sand_l = 0.5
    #    print(time_l,event_time_l)
    testing = time_l in event_time_l
    #    print(testing)
    if testing == True:
        new_marsh = marsh_ll - des
        dz_sand_value_l = tsunami_sand_l
    else:
        dz_sand_value_l = 0.0
        new_marsh = marsh_ll
    return new_marsh, dz_sand_value_l


def check_event_ws_vs(time_l, event_time_l, marsh_ll, des):
    tsunami_sand_l = 0.1
    #    print(time_l,event_time_l)
    testing = time_l in event_time_l
    #    print(testing)
    if testing == True:
        index_event_l = where(event_time_l >= time_l)
        # print(index_event_l[0][0])
        new_marsh = marsh_ll - des[index_event_l[0][0]]
        dz_sand_value_l = tsunami_sand_l
    else:
        dz_sand_value_l = 0.0
        new_marsh = marsh_ll
    return new_marsh, dz_sand_value_l


def check_event_ws_vs2(time_l, event_time_l, marsh_ll, des, dt_l, t_th_ll):
    random.seed()
    tsunami_depo_prob = random.uniform(0.0, 1.0)
    if tsunami_depo_prob <= t_th_ll:
        tsunami_sand_l = 0.1
    else:
        tsunami_sand_l = 0.0
    #    print(time_l,event_time_l)
    # print(time_l, event_time_l,where(event_time_l<=time_l)[0][-1])
    testing = time_l in event_time_l
    #    print(testing)
    if (
        time_l >= event_time_l[0]
        and event_time_l[where(event_time_l <= time_l)[0][-1]] <= time_l
        and event_time_l[where(event_time_l <= time_l)[0][-1]] > time_l - dt_l
        and time_l > 0.0
    ):
        index_event_l = where(event_time_l >= time_l)
        # print(index_event_l[0][0])
        new_marsh = marsh_ll - des[where(event_time_l <= time_l)[0][-1]]
        dz_sand_value_l = tsunami_sand_l
    else:
        dz_sand_value_l = 0.0
        new_marsh = marsh_ll
    return new_marsh, dz_sand_value_l


def const_strati1(
    time_m_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_l
):
    # Stratigraphy ID:
    #   - soil = 1
    #   - upper marsh = 2
    #   - marsh = 3
    #   - mud = 4
    #   - sand - 5
    strati_x_l = []
    strati_y_l = []
    dz_sand_ll = dz_sand_l
    dz_marsh_ll = dz_marsh_l
    dz_mud_ll = dz_mud_l
    dz_umarsh_ll = dz_umarsh_l
    dz_soil_ll = dz_soil_l
    strati_x_l.append(dz_marsh_ll[1])
    strati_y_l.append(1.0)
    for i_s_l in range(1, len(time_m_l)):
        if dz_soil_ll[i_s_l] != 0.0:  # && dz_sand_ll[i_s_l] == 0.0
            strati_x_l.append(strati_x_l[-1] + dz_soil_ll[i_s_l])
            strati_y_l.append(1.0)
        if dz_umarsh_ll[i_s_l] != 0.0:  # && dz_sand_ll[i_s_l] == 0.0
            strati_x_l.append(strati_x_l[-1] + dz_umarsh_ll[i_s_l])
            strati_y_l.append(2.0)
        if dz_marsh_ll[i_s_l] != 0.0:  # && dz_sand_ll[i_s_l] == 0.0
            strati_x_l.append(strati_x_l[-1] + dz_marsh_ll[i_s_l])
            strati_y_l.append(3.0)
        if dz_sand_ll[i_s_l] != 0.0:
            #   println("inside sand: ", i_s_l, " -->", length(strati_x_l))
            strati_x_l.append(strati_x_l[-1] + dz_sand_ll[i_s_l])
            strati_y_l.append(5.0)
        if dz_mud_ll[i_s_l] != 0.0:
            #  println("inside mud: ", i_s_l, " -->", length(strati_x_l))
            strati_x_l.append(strati_x_l[-1] + dz_mud_ll[i_s_l])
            strati_y_l.append(4.0)
    nstrati_x_l = linspace(0, strati_x_l[-1], nn_strati_l)
    nstrati_y_l = zeros(len(nstrati_x_l))

    for i_ns in range(len(nstrati_x_l)):
        for i_s1 in range(1, len(strati_x_l)):
            if (
                nstrati_x_l[i_ns] >= strati_x_l[i_s1 - 1]
                and nstrati_x_l[i_ns] <= strati_x_l[i_s1]
            ):
                nstrati_y_l[i_ns] = strati_y_l[i_s1]
    return nstrati_x_l, nstrati_y_l


def run_lf(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
):
    time_n_l = len(time_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = s_l[0]
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(
                time_l[i_t], event_l, land_s_l[i_t], d_l
            )
            if land_s_l[i_t] <= 0.9 * slr_l[i_t] + s_l[0] and dz_sand_l[i_t] == 0.0:
                dz_mud_l[i_t] = (
                    0.90 * slr_l[i_t] + s_l[0] - land_s_l[i_t]
                ) * mud_depo_l
            elif (
                land_s_l[i_t] > 0.90 * slr_l[i_t] + s_l[0]
                and land_s_l[i_t] <= 1.0 * slr_l[i_t] + s_l[0]
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] > 1.0 * slr_l[i_t] + s_l[0]
                and land_s_l[i_t] <= 1.20 * slr_l[i_t] + s_l[0]
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif land_s_l[i_t] > 1.20 * slr_l[i_t] + s_l[0] and dz_sand_l[i_t] == 0.0:
                dz_soil_l[i_t] = 0.9 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return time_l, land_s_l, dummy_xx_l, dummy_yy_l


def run_lf_vs_cs(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
    u_o_l,
    slr_ref_l,
):
    time_n_l = len(time_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = u_o_l
    nland_s_l = zeros(time_n_l)
    nland_s_l[0] = land_s_l[0]
    ac_space = 0.0
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs2(
                time_l[i_t], event_l, land_s_l[i_t], d_l, dt_l
            )
            ac_space += (
                dz_sand_l[i_t - 1]
                + dz_mud_l[i_t - 1]
                + dz_marsh_l[i_t - 1]
                + dz_umarsh_l[i_t - 1]
                + dz_soil_l[i_t - 1]
            )
            nland_s_l[i_t] = land_s_l[i_t] + ac_space
            if (
                land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) - s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_mud_l[i_t] = (
                    slr_l[i_t] + slr_ref_l - (land_s_l[i_t] + ac_space)
                ) * mud_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) - s_tide_l
                and land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) + s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + s_tide_l
                and land_s_l[i_t] + ac_space
                <= (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_soil_l[i_t] = 0.2 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = u_o_l
            nland_s_l[i_t] = land_s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return (
        time_l,
        land_s_l,
        nland_s_l,
        dummy_xx_l,
        dummy_yy_l,
        dz_sand_l,
        dz_mud_l,
        dz_marsh_l,
        dz_umarsh_l,
        dz_soil_l,
    )


def run_lf_vs_cs_randepo(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
    u_o_l,
    slr_ref_l,
):
    time_n_l = len(time_l)
    # dummy_event1,d_l= find_event_randomslip(ndi_l,time_l[-1],smin_l,smax_l,ucm_l)
    # print("test",ndi_l, smin_l,smax_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = u_o_l
    nland_s_l = zeros(time_n_l)
    nland_s_l[0] = land_s_l[0]
    ac_space = 0.0
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs2(
                time_l[i_t], event_l, land_s_l[i_t], d_l, dt_l
            )
            ac_space += (
                dz_sand_l[i_t - 1]
                + dz_mud_l[i_t - 1]
                + dz_marsh_l[i_t - 1]
                + dz_umarsh_l[i_t - 1]
                + dz_soil_l[i_t - 1]
            )
            nland_s_l[i_t] = land_s_l[i_t] + ac_space
            if (
                land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) - s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_mud_l[i_t] = (
                    slr_l[i_t] + slr_ref_l - (land_s_l[i_t] + ac_space)
                ) * mud_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) - s_tide_l
                and land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) + s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + s_tide_l
                and land_s_l[i_t] + ac_space
                <= (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_soil_l[i_t] = 0.2 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = u_o_l
            nland_s_l[i_t] = land_s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return (
        time_l,
        land_s_l,
        nland_s_l,
        dummy_xx_l,
        dummy_yy_l,
        dz_sand_l,
        dz_mud_l,
        dz_marsh_l,
        dz_umarsh_l,
        dz_soil_l,
    )


def run_lf_vs_cs_rs_1(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    soil_depo_l,
    mud_depo_l,
    marsh_depo_l,
    umarsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
    u_o_l,
    slr_ref_l,
    t_thres_ll,
):
    time_n_l = len(time_l)
    # dummy_event1,d_l= find_event_randomslip(ndi_l,time_l[-1],smin_l,smax_l,ucm_l)
    # print("test",ndi_l, smin_l,smax_l)
    #    d_l = zeros(len(event_l))
    #    for i in range(len(event_l)):
    #        random.seed()
    #        d_l[i] = random.uniform(smin_l,smax_l)
    dz_sand_l = zeros(time_n_l, dtype=float128)
    dz_marsh_l = zeros(time_n_l, dtype=float128)
    dz_umarsh_l = zeros(time_n_l, dtype=float128)
    dz_soil_l = zeros(time_n_l, dtype=float128)
    dz_mud_l = zeros(time_n_l, dtype=float128)
    land_s_l = zeros(time_n_l, dtype=float128)
    land_s_l[0] = u_o_l
    nland_s_l = zeros(time_n_l, dtype=float128)
    nland_s_l[0] = land_s_l[0]
    ac_space = 0.0
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l, dtype=float128)
    eq_l[:] = s_l[:] + Delta_s_l
    land_s_l[0] = u_o_l
    nland_s_l[0] = land_s_l[0]
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if land_s_l[i_t - 1] > 0.0:
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
        else:
            land_s_l[i_t] = 0.5
        # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
        # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
        land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs2(
            time_l[i_t], event_l, land_s_l[i_t], d_l, dt_l, t_thres_ll
        )
        ac_space += (
            dz_sand_l[i_t - 1]
            + dz_mud_l[i_t - 1]
            + dz_marsh_l[i_t - 1]
            + dz_umarsh_l[i_t - 1]
            + dz_soil_l[i_t - 1]
        )
        nland_s_l[i_t] = land_s_l[i_t] + ac_space
        if (
            land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) - s_tide_l
            and dz_sand_l[i_t] == 0.0
        ):
            dz_mud_l[i_t] = (
                slr_l[i_t] + slr_ref_l - (land_s_l[i_t] + ac_space)
            ) * mud_depo_l
        elif (
            land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) - s_tide_l
            and land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) + s_tide_l
            and dz_sand_l[i_t] == 0.0
        ):
            dz_marsh_l[i_t] = marsh_depo_l
        elif (
            land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + s_tide_l
            and land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
            and dz_sand_l[i_t] == 0.0
        ):
            dz_umarsh_l[i_t] = umarsh_depo_l
        elif (
            land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
            and dz_sand_l[i_t] == 0.0
        ):
            dz_soil_l[i_t] = soil_depo_l
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return (
        time_l,
        land_s_l,
        nland_s_l,
        dummy_xx_l,
        dummy_yy_l,
        dz_sand_l,
        dz_mud_l,
        dz_marsh_l,
        dz_umarsh_l,
        dz_soil_l,
    )


def run_lf_vs_cs_rs(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
    u_o_l,
    slr_ref_l,
):
    time_n_l = len(time_l)
    # dummy_event1,d_l= find_event_randomslip(ndi_l,time_l[-1],smin_l,smax_l,ucm_l)
    # print("test",ndi_l, smin_l,smax_l)
    #    d_l = zeros(len(event_l))
    #    for i in range(len(event_l)):
    #        random.seed()
    #        d_l[i] = random.uniform(smin_l,smax_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = u_o_l
    nland_s_l = zeros(time_n_l)
    nland_s_l[0] = land_s_l[0]
    ac_space = 0.0
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs2(
                time_l[i_t], event_l, land_s_l[i_t], d_l, dt_l
            )
            ac_space += (
                dz_sand_l[i_t - 1]
                + dz_mud_l[i_t - 1]
                + dz_marsh_l[i_t - 1]
                + dz_umarsh_l[i_t - 1]
                + dz_soil_l[i_t - 1]
            )
            nland_s_l[i_t] = land_s_l[i_t] + ac_space
            if (
                land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) - s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_mud_l[i_t] = (
                    slr_l[i_t] + slr_ref_l - (land_s_l[i_t] + ac_space)
                ) * mud_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) - s_tide_l
                and land_s_l[i_t] + ac_space <= (slr_l[i_t] + slr_ref_l) + s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + s_tide_l
                and land_s_l[i_t] + ac_space
                <= (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + slr_ref_l) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_soil_l[i_t] = 0.2 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = u_o_l
            nland_s_l[i_t] = land_s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return (
        time_l,
        land_s_l,
        nland_s_l,
        dummy_xx_l,
        dummy_yy_l,
        dz_sand_l,
        dz_mud_l,
        dz_marsh_l,
        dz_umarsh_l,
        dz_soil_l,
    )


def run_lf_vs1(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
):
    time_n_l = len(time_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = s_l[0]
    nland_s_l = zeros(time_n_l)
    nland_s_l[0] = land_s_l[0]
    ac_space = 0.0
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs(
                time_l[i_t], event_l, land_s_l[i_t], d_l
            )
            ac_space += (
                dz_sand_l[i_t - 1]
                + dz_mud_l[i_t - 1]
                + dz_marsh_l[i_t - 1]
                + dz_umarsh_l[i_t - 1]
                + dz_soil_l[i_t - 1]
            )
            nland_s_l[i_t] = land_s_l[i_t] + ac_space
            if (
                land_s_l[i_t] + ac_space <= (slr_l[i_t] + s_l[0]) - s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_mud_l[i_t] = (
                    slr_l[i_t] + s_l[0] - (land_s_l[i_t] + ac_space)
                ) * mud_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + s_l[0]) - s_tide_l
                and land_s_l[i_t] + ac_space <= (slr_l[i_t] + s_l[0]) + s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + s_l[0]) + s_tide_l
                and land_s_l[i_t] + ac_space <= (slr_l[i_t] + s_l[0]) + 2.9 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif (
                land_s_l[i_t] + ac_space > (slr_l[i_t] + s_l[0]) + 2.0 * s_tide_l
                and dz_sand_l[i_t] == 0.0
            ):
                dz_soil_l[i_t] = 0.2 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = s_l[i_t]
            nland_s_l[i_t] = land_s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return (
        time_l,
        land_s_l,
        nland_s_l,
        dummy_xx_l,
        dummy_yy_l,
        dz_sand_l,
        dz_mud_l,
        dz_marsh_l,
        dz_umarsh_l,
        dz_soil_l,
    )


def run_lf_vs(
    time_l,
    event_l,
    Delta_s_l,
    d_l,
    s_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_ll,
    rho_l,
    s_tide_l,
):
    time_n_l = len(time_l)
    dz_sand_l = zeros(time_n_l)
    dz_marsh_l = zeros(time_n_l)
    dz_umarsh_l = zeros(time_n_l)
    dz_soil_l = zeros(time_n_l)
    dz_mud_l = zeros(time_n_l)
    land_s_l = zeros(time_n_l)
    land_s_l[0] = s_l[0]
    #    rho_l = 0.015125
    #    rho_l = 0.005125
    dt_l = time_l[2] - time_l[1]
    eq_l = zeros(time_n_l)
    eq_l[:] = s_l[:] + Delta_s_l
    #  print(shape(time_l),shape(event_l),shape(d_l),shape(s_l),shape(slr_l),shape(land_s_l))
    for i_t in range(1, time_n_l):
        #     print(i_t, time_l[i_t],event_l)
        if time_l[i_t] >= min(event_l):
            land_s_l[i_t] = (
                land_s_l[i_t - 1]
                + (
                    land_s_l[i_t - 1]
                    / eq_l[i_t]
                    * rho_l
                    * (eq_l[i_t] - land_s_l[i_t - 1])
                )
                * dt_l
            )
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            # land_s_l[i_t], dz_sand_l[i_t] = check_event_ws1(time_l[i_t], event_l, land_s_l[i_t], d_l)
            land_s_l[i_t], dz_sand_l[i_t] = check_event_ws_vs(
                time_l[i_t], event_l, land_s_l[i_t], d_l
            )
            if land_s_l[i_t] <= 0.9 * slr_l[i_t] + s_l[0] and dz_sand_l[i_t] == 0.0:
                dz_mud_l[i_t] = (
                    0.90 * slr_l[i_t] + s_l[0] - land_s_l[i_t]
                ) * mud_depo_l
            elif (
                land_s_l[i_t] > 0.90 * slr_l[i_t] + s_l[0]
                and land_s_l[i_t] <= 1.0 * slr_l[i_t] + s_l[0]
                and dz_sand_l[i_t] == 0.0
            ):
                dz_marsh_l[i_t] = marsh_depo_l
            elif (
                land_s_l[i_t] > 1.0 * slr_l[i_t] + s_l[0]
                and land_s_l[i_t] <= 1.20 * slr_l[i_t] + s_l[0]
                and dz_sand_l[i_t] == 0.0
            ):
                dz_umarsh_l[i_t] = 0.9 * marsh_depo_l
            elif land_s_l[i_t] > 1.20 * slr_l[i_t] + s_l[0] and dz_sand_l[i_t] == 0.0:
                dz_soil_l[i_t] = 0.2 * marsh_depo_l
        elif time_l[i_t] < min(event_l):
            land_s_l[i_t] = s_l[i_t]
    dummy_xx_l, dummy_yy_l = const_strati1(
        time_l, dz_sand_l, dz_marsh_l, dz_umarsh_l, dz_soil_l, dz_mud_l, nn_strati_ll
    )
    return time_l, land_s_l, dummy_xx_l, dummy_yy_l


def calc_para(
    time_l,
    event1_l,
    Delta_s_l,
    slip_values_l,
    slr_l,
    mud_depo_l,
    marsh_depo_l,
    nn_strati_l,
    rho_l,
    sigma_tide_l,
    cross_section_l,
    slr_reference_level_l,
    imc,
):
    # print(imc, cross_section_l[imc], event1_l)
    s_l = linspace(cross_section_l, cross_section_l, len(time_l))
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs(
        time_l,
        event1_l,
        Delta_s_l,
        slip_values_l,
        s_l,
        slr_l,
        mud_depo_l,
        marsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l,
        slr_reference_level_l,
    )
    return (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
        slr_l + slr_reference_level_l,
    )


def calc_para_1(
    time_l,
    event1_l,
    Delta_s_l,
    slip_values_l,
    slr_l,
    nsoil_min_l,
    nsoil_max_l,
    nmud_min_l,
    nmud_max_l,
    nmarsh_min_l,
    nmarsh_max_l,
    nn_strati_l,
    rho_l,
    sigma_tide_l,
    cross_section_l,
    slr_reference_level_l,
    t_thres_l,
    imc,
):
    ##### depo rates random
    print(event1_l)
    random.seed()
    mud_depo_l = random.uniform(nmud_min_l, nmud_max_l)
    random.seed()
    marsh_depo_l = random.uniform(nmarsh_min_l, nmarsh_max_l)
    random.seed()
    soil_depo_l = random.uniform(nsoil_min_l, nsoil_max_l)
    depo_rates_l = []
    depo_rates_l.append(mud_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(0.9 * marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(soil_depo_l / (time_l[1] - time_l[0]))
    n_di_l = len(event1_l)
    s_l = linspace(cross_section_l, cross_section_l, len(time_l))
    # time1_l, land1_l,nland1_l,dx1_l,dy1_l,dz_sa_l,dz_mu_l,dz_ma_l,dz_um_l,dz_so_l = run_lf_vs_cs_randepo(time_l, event1_l, Delta_s_l,slip_l, s_l, slr_l, mud_depo_l, marsh_depo_l, nn_strati_l,rho_l,sigma_tide_l,cross_section_l,slr_reference_level_l)
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs_rs_1(
        time_l,
        event1_l,
        Delta_s_l,
        slip_values_l,
        s_l,
        slr_l,
        soil_depo_l,
        mud_depo_l,
        marsh_depo_l,
        umarsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l,
        slr_reference_level_l,
        t_thres_l,
    )
    return (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
        slr_l + slr_reference_level_l,
        slip_values_l,
        depo_rates_l,
        event1_l,
        n_di_l,
        imc,
    )


def calc_para_2(
    time_l,
    event1_l,
    Delta_s_l,
    n_di_l,
    slip_min_l,
    slip_max_l,
    uc_mode_l,
    slr_l,
    nsoil_min_l,
    nsoil_max_l,
    nmud_min_l,
    nmud_max_l,
    nmarsh_min_l,
    nmarsh_max_l,
    nn_strati_l,
    rho_l,
    sigma_tide_l,
    cross_section_l,
    slr_reference_level_l,
    t_thres_l,
    imc,
):
    #####slip and depo rates random
    random.seed()
    dummy_event1, slip_values_l = find_event_randomslip(
        n_di_l, time_l[-1], slip_min_l, slip_max_l, uc_mode_l
    )
    random.seed()
    mud_depo_l = random.uniform(nmud_min_l, nmud_max_l)
    random.seed()
    marsh_depo_l = random.uniform(nmarsh_min_l, nmarsh_max_l)
    random.seed()
    soil_depo_l = random.uniform(nsoil_min_l, nsoil_max_l)
    depo_rates_l = []
    depo_rates_l.append(mud_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(0.9 * marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(soil_depo_l / (time_l[1] - time_l[0]))
    #    print(imc,slip_values_l,event1_l)
    # print(imc, cross_section_l[imc], event1_l)
    s_l = linspace(cross_section_l, cross_section_l, len(time_l))
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs_rs_1(
        time_l,
        event1_l,
        Delta_s_l,
        slip_values_l,
        s_l,
        slr_l,
        soil_depo_l,
        mud_depo_l,
        marsh_depo_l,
        umarsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l,
        slr_reference_level_l,
        t_thres_l,
    )
    return (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
        slr_l + slr_reference_level_l,
        slip_values_l,
        depo_rates_l,
        event1_l,
        n_di_l,
        imc,
    )


def calc_para_3(
    time_l,
    Delta_s_l,
    n_di_l,
    slip_min_l,
    slip_max_l,
    uc_mode_l,
    slr_l,
    nsoil_min_l,
    nsoil_max_l,
    nmud_min_l,
    nmud_max_l,
    nmarsh_min_l,
    nmarsh_max_l,
    nn_strati_l,
    rho_l,
    sigma_tide_l,
    cross_section_l,
    slr_reference_level_l,
    t_thres_l,
    imc,
):
    #####slip and depo rates random
    random.seed()
    event1_l, slip_values_l = find_event_randomslip(
        n_di_l, time_l[-1], slip_min_l, slip_max_l, uc_mode_l
    )
    random.seed()
    mud_depo_l = random.uniform(nmud_min_l, nmud_max_l)
    random.seed()
    marsh_depo_l = random.uniform(nmarsh_min_l, nmarsh_max_l)
    random.seed()
    soil_depo_l = random.uniform(nsoil_min_l, nsoil_max_l)
    depo_rates_l = []
    depo_rates_l.append(mud_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(0.9 * marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(soil_depo_l / (time_l[1] - time_l[0]))
    #    print(imc,slip_values_l,event1_l)
    # print(imc, cross_section_l[imc], event1_l)
    s_l = linspace(cross_section_l, cross_section_l, len(time_l))
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs_rs_1(
        time_l,
        event1_l,
        Delta_s_l,
        slip_values_l,
        s_l,
        slr_l,
        soil_depo_l,
        mud_depo_l,
        marsh_depo_l,
        umarsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l,
        slr_reference_level_l,
        t_thres_l,
    )
    return (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
        slr_l + slr_reference_level_l,
        slip_values_l,
        depo_rates_l,
        event1_l,
        n_di_l,
        imc,
    )


def calc_para_4(
    time_l,
    Delta_s_l,
    n_min_l,
    n_max_l,
    slip_min_l,
    slip_max_l,
    uc_mode_l,
    slr_l,
    nsoil_min_l,
    nsoil_max_l,
    nmud_min_l,
    nmud_max_l,
    nmarsh_min_l,
    nmarsh_max_l,
    nn_strati_l,
    rho_l,
    sigma_tide_l,
    cross_section_l,
    slr_reference_level_l,
    t_thres_l,
    imc,
):
    #####slip and depo rates random
    random.seed()
    n_di_l = random.randint(n_min_l, n_max_l + 1)
    random.seed()
    event1_l, slip_values_l = find_event_randomslip(
        n_di_l, time_l[-1], slip_min_l, slip_max_l, uc_mode_l
    )
    random.seed()
    mud_depo_l = random.uniform(nmud_min_l, nmud_max_l)
    random.seed()
    marsh_depo_l = random.uniform(nmarsh_min_l, nmarsh_max_l)
    random.seed()
    soil_depo_l = random.uniform(nsoil_min_l, nsoil_max_l)
    random.seed()
    umarsh_depo_l = random.uniform(0.1 * nmarsh_min_l, 0.5 * nmarsh_max_l)
    depo_rates_l = []
    depo_rates_l.append(mud_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(marsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(umarsh_depo_l / (time_l[1] - time_l[0]))
    depo_rates_l.append(soil_depo_l / (time_l[1] - time_l[0]))
    #    print(imc,slip_values_l,event1_l)
    # print(imc, cross_section_l[imc], event1_l)
    s_l = linspace(cross_section_l, cross_section_l, len(time_l))
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs_rs_1(
        time_l,
        event1_l,
        Delta_s_l,
        slip_values_l,
        s_l,
        slr_l,
        soil_depo_l,
        mud_depo_l,
        marsh_depo_l,
        umarsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l,
        slr_reference_level_l,
        t_thres_l,
    )
    return (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
        slr_l + slr_reference_level_l,
        slip_values_l,
        depo_rates_l,
        event1_l,
        n_di_l,
        imc,
    )


def cyclic_slr(time_l, amp_l, period_l, phase_l):
    return amp_l * sin(2.0 * pi * (time_l + phase_l) / period_l)


def find_event_timeslip(n_eq_l, end_time_l, slip_budget_l):
    from numpy import random

    event_a_l = []
    slip_a_l = []
    sb_l = slip_budget_l / n_eq_l
    sa_l = 0.5 * sb_l
    eb_l = end_time_l / n_eq_l
    ea_l = 0.0
    event_l = 0.0
    slip_l = 0.0
    for i in range(n_eq_l):
        if i == 0:
            t_event_l = 10.0
        else:
            t_event_l = random.uniform(ea_l, eb_l)
        v_slip_l = random.uniform(sa_l, sb_l)
        event_l += t_event_l
        slip_l += v_slip_l
        event_a_l.append(event_l)
        slip_a_l.append(v_slip_l)
        ea_l = t_event_l + 25.0
        eb_l = (end_time_l - event_l) / (n_eq_l - i)
        sb_l = (slip_budget_l - slip_l) / (n_eq_l - i)
        sa_l = 0.5 * sb_l
        # print(i, v_slip_l,sum(slip_a_l))
    event_a_l = array(event_a_l)
    return floor(event_a_l), slip_a_l


def find_event_randomslip(n_di_l, end_time_l, slip_min_l, slip_max_l, uc_mode_l):
    from numpy import random

    event_a_l = []
    slip_a_l = []
    event_l = 0.0
    slip_l = 0.0
    ddx_l = 0.5
    st = 0.0
    for i in range(n_di_l):
        if i == 0:
            # print(uc_mode_l)
            if uc_mode_l == 1:
                ea_l = 1.0
                eb_l = end_time_l / n_di_l
            elif uc_mode_l == 2:
                ea_l = 5.0
                eb_l = 5.0
        else:
            ea_l = t_event_l + 50.5
            eb_l = ea_l + (end_time_l - ea_l) / (n_di_l - i)
        t_event_l = random.uniform(ea_l, eb_l)
        event_l += t_event_l
        event_a_l.append(t_event_l)
        slip_a_l.append(random.uniform(slip_min_l, slip_max_l))
    event_a_l = array(event_a_l)
    return floor(event_a_l), slip_a_l


def find_event_times(n_di_l, end_time_l, disaster_budget_l):
    from numpy import random

    event_a_l = []
    slip_a_l = []
    avergage_v_l = disaster_budget_l / n_di_l
    event_l = 0.0
    slip_l = 0.0
    dummy_budget_l = disaster_budget_l
    ddx_l = 0.5
    st = 0.0
    for i in range(n_di_l):
        if i == 0:
            ea_l = 0.5
            eb_l = end_time_l / n_di_l
            sb_l = disaster_budget_l / n_di_l
            sa_l = 0.5 * sb_l
        else:
            ea_l = t_event_l + 50.5
            eb_l = ea_l + (end_time_l - ea_l) / (n_di_l - i)
            sa_l = 0.5 * sb_l
            sb_l = (disaster_budget_l - slip_l) / (n_di_l - i)
        t_event_l = random.uniform(ea_l, eb_l)
        v_slip_l = random.uniform(sa_l, sb_l)
        if i < n_di_l - 1:
            dummy_budget_l -= st
            daverage_value_l = dummy_budget_l / (n_di_l - i)
            st = random.uniform(
                daverage_value_l - 0.5 * daverage_value_l,
                daverage_value_l + 0.5 * daverage_value_l,
            )
        elif i == n_di_l - 1:
            dummy_budget_l -= st
            st = (dummy_budget_l) / (n_di_l - i)
        event_l += t_event_l
        slip_l += v_slip_l
        event_a_l.append(t_event_l)
        slip_a_l.append(st)
    event_a_l = array(event_a_l)
    return floor(event_a_l), slip_a_l


def reshape_ij(i_t_l, n_j_l):
    m_mod_l = i_t_l % n_j_l
    incs = int(floor(i_t_l / n_j_l))
    return incs, m_mod_l


def new_para_func(
    rho_l,
    mud_depo_l,
    marsh_depo_l,
    Delta_s_l,
    n_eq_l,
    slip_budget_l,
    nn_strati_l,
    slr_l,
    sigma_tide_l,
    slr_reference_level_l,
    time_l,
    cross_section_l,
    event_a_l,
    slip_a_l,
    imc,
):
    i_mc_i, i_cs_l = reshape_ij(imc, len(cross_section_l))
    s_l = linspace(cross_section_l[i_cs_l], cross_section_l[i_cs_l], len(time_l))
    (
        time1_l,
        land1_l,
        nland1_l,
        dx1_l,
        dy1_l,
        dz_sa_l,
        dz_mu_l,
        dz_ma_l,
        dz_um_l,
        dz_so_l,
    ) = run_lf_vs_cs(
        time_l,
        event_a_l[:, i_mc_i],
        Delta_s_l,
        slip_a_l[:, i_mc_i],
        s_l,
        slr_l,
        mud_depo_l,
        marsh_depo_l,
        nn_strati_l,
        rho_l,
        sigma_tide_l,
        cross_section_l[i_cs_l],
        slr_reference_level_l,
    )
    return i_mc_i, i_cs_l, dx1_l, dy1_l, time1_l, land1_l, nland1_l


def read_input(inputfile):
    """
    numEQ_min   Reading input data from bouler.in
    """
    from numpy import append

    #    inputfile = 'boulder.in'
    with open(inputfile) as f:
        lines = f.readlines()
        dummy = []
        for line in lines:
            name_l = line.split()[0]
            if name_l == "model_id:":
                dummy.append(line.split()[-1])
            elif name_l in (
                "strati_len:",
                "time_len:",
                "numEQ_min:",
                "numEQ_max:",
                "num_mc:",
                "num_proc:",
            ):
                dummy.append(int(line.split()[-1]))
            else:
                dummy.append(float(line.split()[-1]))
    print(dummy)
    return dummy
